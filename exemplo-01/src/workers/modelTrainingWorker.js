import 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
import { workerEvents } from '../events/constants.js';

console.log('Model training worker initialized');
let _globalCtx = {};
let _model = null;
const WEIGHTS = {
    //item mais importante para recomendar algo
    category: 0.4,
    color: 0.3,
    price: 0.2,
    // item menos importante para recomendar algo
    age: 0.1
};
 const normalize = (value, min, max) => (value - min) / ((max - min) || 1);

 // treina a rede neural para identificar padrões de compra dos usuários e recomendar produtos com base nas idades
 // ou seja, uma pessoa de 25 anos que comprou um produto, a rede neural vai aprender que pessoas de 25 anos tendem
 //  a comprar esse produto e recomendar para outras pessoas de 25 anos
 function makeContext(products, users) {
        const ages = users.map(u => u.age);
        const prices = products.map(p => p.price);

        const minAge = Math.min(...ages)
        const maxAge = Math.max(...ages)

        const minPrice = Math.min(...prices)
        const maxPrice = Math.max(...prices)

        const colors = [...new Set(products.map(p => p.color))];
        const categories = [...new Set(products.map(p => p.category))];

        const colorIndex = Object.fromEntries(
            colors.map((color, index) => {
               return [color, index]
            })
        )

        const categoriesIndex = Object.fromEntries(
            categories.map((category, index) => {
               return [category, index]
            })
        )
        //Computar a media de idade dos compradores por produto
        // (ajuda a personalizar)
        const midAge = (minAge + maxAge) / 2;
        const ageSums = {}
        const ageCounts = {}

        users.forEach(user => {
            user.purchases.forEach(p => {
                //Soma de todas idades
                ageSums[p.name] = (ageSums[p.name] || 0) + user.age
                //Soma quantas idades a gente tem
                ageCounts[p.name] = (ageCounts[p.name] || 0) + 1
            })
        });
        // Calcula a média por produto depois de contar todas as compras.
        const productAverageNorm = Object.fromEntries(
            products.map(product => {
                const avg = ageCounts[product.name]
                    ? ageSums[product.name] / ageCounts[product.name]
                    : midAge;

                return [product.name, normalize(avg, minAge, maxAge)];
            })
        );

        return {
            products,
            users,
            colorIndex,
            categoriesIndex,
            productAverageNorm,
            minAge,
            maxAge,
            minPrice,
            maxPrice,
            numCategories: categories.length,
            numColors: colors.length,
            // price + age + color + category
            dimensions: 2 + categories.length + colors.length,
        }
    }

const oneHotWeighted = (index, length, weight) => tf.oneHot(index, length).cast('float32').mul(weight);
function encodeProduct(product, context) {
    //primeiro, definir os pesos (definidor no inicio do arquivo)
    // normalizar o preço do produto para o intervalo [0, 1] e multiplicar pelo peso definido
    // aplicando o peso para a recomendação do produto com base no preço
    const price = tf.tensor1d([
        normalize(product.price, context.minPrice, context.maxPrice) * WEIGHTS.price,
    ])
    const age = tf.tensor1d([
        (context.productAverageNorm[product.name] ?? 0.5) * WEIGHTS.age
    ])

    //Gera um numero de 0 - 1 baseado na quantidade
    //de categorias que existe dentro de nosso sistema
    //e o nosso peso
    const category = oneHotWeighted(
        context.categoriesIndex[product.category],
        context.numCategories,
        WEIGHTS.category
    )

    const color = oneHotWeighted(
        context.colorIndex[product.color],
        context.numColors,
        WEIGHTS.color
    )

    return tf.concat1d([price, age, category, color]);

}

// funcao usada para retornar o perfil de compra deste usuario em especifico 
function encodeUser(user, context) {
    if(user.purchases.length){
        return tf.stack(user.purchases.map(
            product => encodeProduct(product, context)
        ))
        .mean(0)
        .reshape([
            1,
            context.dimensions
        ])
    }

    return tf.concat1d([
        tf.zeros([1]), //preco ignorado
        tf.tensor1d([
            normalize(user.age, context.minAge, context.maxAge) * WEIGHTS.age
        ]),
        tf.zeros([context.numCategories]), // categoria ignorada
        tf.zeros([context.numColors]) // color ignorada
    ]).reshape([
        1,
        context.dimensions
    ])
}


function createTrainingData( context ) {
    const inputs = [];
    const labels = [];
    context.users
    .filter(u => u.purchases.length)
    .forEach(user => {
        const uservector = encodeUser(user, context).dataSync();
        context.products.forEach(product => {
            const productVector = encodeProduct(product, context).dataSync();

            const label = user.purchases.some(purchases => purchases.name === product.name) ? 1 : 0;

            //combinar user + product 
            inputs.push([...uservector, ...productVector]);
            labels.push(label);
        })
        ;
    })
    return{
        xs: tf.tensor2d(inputs),
        ys: tf.tensor2d(labels, [labels.length, 1]),
        // tamanho = userVector + productVector
        inputDimensions: context.dimensions * 2,
    }
}

async function configureNeuralNetAndTrain(trainData) {

    const model = tf.sequential();
    model.add(
        tf.layers.dense({
        inputShape: [trainData.inputDimensions],
        units: 128,
        activation: 'relu'
    }))

    //64 neuronios, comecando a comprimir as informacoes 
    // relu extraindo as combinacoes mais importantes, e descartando as menos importantes
    model.add(tf.layers.dense({
        units: 64,
        activation: 'relu'
    }))
    //32 neuronios, comprimindo mais ainda as informacoes 
    // relu ainda extraindo as combinacoes mais importantes, e descartando as menos importantes
        model.add(tf.layers.dense({
        units: 32,
        activation: 'relu'
    }))

    //Camada de saida
    // apenas 1 neuronio que vai nos dizer se o usuario vai comprar ou nao o produto
    model.add(tf.layers.dense({
        units: 1,
        activation: 'sigmoid'
    }))

    model.compile({
        optimizer: tf.train.adam(0.01),
        loss: 'binaryCrossentropy',
        metrics: ['accuracy']
    })

    await model.fit(trainData.xs, trainData.ys,{
        epochs: 100,
        batchSize: 32,
        shuffle: true,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
              postMessage({
        type: workerEvents.trainingLog,
        epoch: epoch,
        loss: logs.loss,
        accuracy: logs.acc
    });
            }
        }
    })
    return model;
}
async function trainModel({ users }) {
    console.log('Training model with users:', users)

    postMessage({ type: workerEvents.progressUpdate, progress: { progress: 50 } });
    const products = await (await fetch('/data/products.json')).json();

    const context = makeContext(products, users);
    context.productVectors = products.map(product => {
        return {
            name: product.name,
            //quando indentificar a probabilidade esta, ja temos os dados no meta dados
            meta: {...product},
            vector: encodeProduct(product, context).dataSync()
        }
    })
    console.log('Product vectors:', context.productVectors);

    _globalCtx = context;
    const trainData = createTrainingData(context);
     _model = await configureNeuralNetAndTrain(trainData);

        postMessage({ type: workerEvents.progressUpdate, progress: { progress: 100 } });
        postMessage({ type: workerEvents.trainingComplete });


}
function recommend(user ) {
    if (!_model ) return;
    const context = _globalCtx;
    const userVector = encodeUser(user, context).dataSync();
    const inputs = context.productVectors.map(({vector}) =>{
        return  [...userVector, ...vector]
    });
    const inputTensor = tf.tensor2d(inputs);
    const predictions = _model.predict(inputTensor);

    const scores = predictions.dataSync();
    const recommendations = context.productVectors.map((item, index) => {
        return {
            ...item.meta,
            name: item.name,
            score: scores[index] //previsao do modelo para este produto

        }
    })

    const sortedItems = recommendations
    .sort((a, b) => b.score - a.score);
    postMessage({
        type: workerEvents.recommend,
        user,
        recommendations: sortedItems
     });
}


const handlers = {
    [workerEvents.trainModel]: trainModel,
    [workerEvents.recommend]: d => recommend(d.user, _globalCtx),
};

self.onmessage = e => {
    const { action, ...data } = e.data;
    if (handlers[action]) handlers[action](data);
};
