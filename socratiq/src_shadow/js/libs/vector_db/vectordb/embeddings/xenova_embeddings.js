// Optional Study adapters. Each model owns a separate in-flight initialization.
// Discard a failed load so the next request can retry.
export function createEmbedder(modelName, initialize = loadModel) {
    let loading;
    return async text => {
        loading ??= initialize(modelName).catch(error => {
            loading = undefined;
            throw error;
        });
        const model = await loading;
        const embeddings = await model(text, {
            pooling: 'mean',
            normalize: true,
            quantize: true,
            precision: 'binary',
        });
        return embeddings.data;
    };
}

async function loadModel(modelName) {
    const {pipeline, env} = await import('@xenova/transformers');
    env.allowLocalModels = false;
    // Work around onnxruntime-web threading issue microsoft/onnxruntime#14445.
    env.backends.onnx.wasm.numThreads = 1;
    return pipeline('feature-extraction', modelName);
}
