importScripts('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest');

const MODEL_PATH = `yolov5n_web_model/model.json`;
const LABELS_PATH = `yolov5n_web_model/labels.json`;
const INPUT_MODEL_DIMENSIONS = 640;

let _labels =[];
let _model = null;

async function loadModelAndLabels() {
    await tf.ready();

    _labels = await (await fetch(LABELS_PATH)).json();
    _model = await tf.loadGraphModel(MODEL_PATH);

    //warmup
    const dummyInput = td.ones(_model.inputs[0].shape);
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
    output.foreach(t => t.dispose());

    return {
        boxes: boxesData,
        scores: scoresData,
        classes: classesData
    }
}
 
loadModelAndLabels();

self.onmessage = async ({ data }) => {
    if (data.type !== 'predict') return
    if (!_model) return; 

    const input = preprocessImage(data.imageData);
    const { width, height } = data.image;

    const inferenceResults = await runInference(input)
    postMessage({
        type: 'prediction',
        x: 400,
        y: 400,
        score: 0
    });


};

console.log('🧠 YOLOv5n Web Worker initialized');
