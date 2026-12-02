importScripts('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest');

const MODEL_PATH = `yolov5n_web_model/model.json`;
const LABELS_PATH = `yolov5n_web_model/labels.json`;
const INPUT_MODEL_DIMENSIONS = 640;
const CLASS_THRESHOLD = 0.4;

let _labels =[];
let _model = null;

async function loadModelAndLabels() {
    await tf.ready();

    _labels = await (await fetch(LABELS_PATH)).json();
    _model = await tf.loadGraphModel(MODEL_PATH);

    //warmup
    const dummyInput = tf.ones(_model.inputs[0].shape);
    await _model.executeAsync(dummyInput);
    tf.dispose(dummyInput);

    postMessage({ type: 'model-loaded' });
}

/**
 * Pre processa as imagens aceita pelo Yolo
 * tf.browser.fromPixels() - Converte uma imagem HTML para um tensor
 * tf.image.resizeBilinear() - Redimensiona a imagem para o tamanho aceito pelo modelo
 * .div(255) - Normaliza os valores dos pixels para o intervalo [0, 1]
 * .expandDims(0) - Adiciona uma dimensão extra para representar o batch size
 * 
 * Usamos o tidy para a garantia que tudo isso seja temporario e limpo da 
 * memoria assim que a função terminar de executar, evitando vazamentos de memória.
 */

 function preprocessImage(input) {
    return tf.tidy(() => {
        const image = tf.browser.fromPixels(input);
        return tf.image
        .resizeBilinear(image, [INPUT_MODEL_DIMENSIONS, INPUT_MODEL_DIMENSIONS])
        .div(255)
        .expandDims(0);
    });

 }

async function runInference(tensor) {
    const output = await _model.executeAsync(tensor);
    tf.dispose(tensor);

    //Assuem que as primeiras 3 saídas do modelo são:
    //boxes, scores e classes

    const [boxes, scores, classes] = output.slice(0, 3);
    const [boxesData, scoresData, classesData] = await Promise.all([
        boxes.data(),
        scores.data(),
        classes.data()
    ]);

    //Dispose para poder limpar os dados da memoria
    output.forEach(t => t.dispose());

    return {
        boxes: boxesData,
        scores: scoresData,
        classes: classesData
    }
}

/*
    aplica o limitador de confianca (CLASS_THRESHOLD) 
    filtra apenas os objetos que queremos (no caso, 'kite')
    Converte as coordenadas normalizadas para coordenadas de pixel
    Calcula o centro do bounding box

    Uso do generator (function*)
    - Permite enviar cada predicao assim que processada, sem criar lista intermediaria 
*/

 
function *processPrediction({ boxes, scores, classes }, width, height) {
    for (let i = 0; i < scores.length; i++) {
        if(scores[i] > CLASS_THRESHOLD) continue;

        const label = _labels[classes[i]];

        if( label !== 'kite') continue;
        
        let [x1, y1, x2, y2] = boxes.slice(i * 4, (i + 1) * 4);
        x1 *= width;
        y1 *= height;
        x2 *= width;
        y2 *= height;

        const boxWidth = x2 - x1;;
        const boxHeight = y2 - y1;
        const centerX = x1 + boxWidth / 2;
        const centerY = y1 + boxHeight / 2;

        yield{
            x: centerX,
            y: centerY,
            score: (scores[i] * 100).toFixed(2),
        }


    }
}
loadModelAndLabels();

self.onmessage = async ({ data }) => {
    if (data.type !== 'predict') return
    if (!_model) return; 

    const input = preprocessImage(data.image);
    const { width, height } = data.image;

    const inferenceResults = await runInference(input)

    for (const prediction of processPrediction(inferenceResults, width, height)){
        console.log('🧠 Prediction:', prediction);
         postMessage({
        type: 'prediction',
        ...prediction
    });

    }
   

};

console.log('🧠 YOLOv5n Web Worker initialized');
