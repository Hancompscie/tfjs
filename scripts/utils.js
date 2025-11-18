class ModelManager {
    constructor() {
        this.model = null;
        this.isModelLoaded = false;
        this.customModel = null;
    }

    async loadMobileNet() {
        try {
            console.log('Loading MobileNet model...');
            this.model = await mobilenet.load({
                version: 2,
                alpha: 1.0
            });
            this.isModelLoaded = true;
            console.log('MobileNet model loaded successfully');
            return this.model;
        } catch (error) {
            console.error('Error loading model:', error);
            throw error;
        }
    }

    async createCustomModel(numClasses = 10) {
        const model = tf.sequential({
            layers: [
                tf.layers.conv2d({
                    inputShape: [224, 224, 3],
                    filters: 32,
                    kernelSize: 3,
                    activation: 'relu'
                }),
                tf.layers.maxPooling2d({ poolSize: 2 }),
                tf.layers.conv2d({
                    filters: 64,
                    kernelSize: 3,
                    activation: 'relu'
                }),
                tf.layers.maxPooling2d({ poolSize: 2 }),
                tf.layers.conv2d({
                    filters: 64,
                    kernelSize: 3,
                    activation: 'relu'
                }),
                tf.layers.flatten(),
                tf.layers.dense({ units: 512, activation: 'relu' }),
                tf.layers.dropout({ rate: 0.5 }),
                tf.layers.dense({ units: numClasses, activation: 'softmax' })
            ]
        });

        model.compile({
            optimizer: tf.train.adam(0.001),
            loss: 'categoricalCrossentropy',
            metrics: ['accuracy']
        });

        this.customModel = model;
        return model;
    }

    async trainCustomModel(trainingData, trainingLabels, epochs = 50, batchSize = 32) {
        if (!this.customModel) {
            await this.createCustomModel();
        }

        const history = await this.customModel.fit(trainingData, trainingLabels, {
            epochs: epochs,
            batchSize: batchSize,
            validationSplit: 0.2,
            callbacks: {
                onEpochEnd: (epoch, logs) => {
                    const progress = ((epoch + 1) / epochs) * 100;
                    this.updateTrainingProgress(progress, logs);
                }
            }
        });

        return history;
    }

    updateTrainingProgress(progress, logs) {
        const progressElement = document.getElementById('trainingProgress');
        if (progressElement) {
            progressElement.innerHTML = `
                <div class="progress-bar">
                    <div class="progress-fill" style="width: ${progress}%"></div>
                </div>
                <div>Epoch Progress: ${progress.toFixed(1)}%</div>
                <div>Loss: ${logs?.loss?.toFixed(4) || 'N/A'}</div>
                <div>Accuracy: ${logs?.acc?.toFixed(4) || 'N/A'}</div>
            `;
        }
    }

    async classifyImage(imageElement) {
        if (!this.isModelLoaded) {
            throw new Error('Model not loaded');
        }

        const startTime = performance.now();
        const predictions = await this.model.classify(imageElement);
        const endTime = performance.now();

        return {
            predictions: predictions,
            inferenceTime: endTime - startTime
        };
    }

    async extractFeatures(imageElement) {
        if (!this.isModelLoaded) {
            await this.loadMobileNet();
        }

        const activation = this.model.infer(imageElement, true);
        return activation;
    }

    dispose() {
        if (this.model) {
            this.model.dispose();
        }
        if (this.customModel) {
            this.customModel.dispose();
        }
    }
}

class ImageProcessor {
    static preprocessImage(imageElement) {
        return tf.tidy(() => {
            const tensor = tf.browser.fromPixels(imageElement)
                .resizeNearestNeighbor([224, 224])
                .toFloat()
                .expandDims();
            
            return tensor;
        });
    }

    static createSyntheticData(numSamples = 1000, imageSize = [224, 224, 3], numClasses = 10) {
        const images = tf.randomNormal([numSamples, ...imageSize]);
        const labels = tf.oneHot(
            tf.randomUniform([numSamples], 0, numClasses, 'int32'),
            numClasses
        );
        
        return { images, labels };
    }

    static normalizeTensor(tensor) {
        return tf.tidy(() => {
            const mean = tensor.mean();
            const std = tensor.sub(mean).square().mean().sqrt();
            return tensor.sub(mean).div(std);
        });
    }
}

class PerformanceMonitor {
    constructor() {
        this.memoryUpdateInterval = null;
    }

    startMonitoring() {
        this.updateMemoryUsage();
        this.memoryUpdateInterval = setInterval(() => {
            this.updateMemoryUsage();
        }, 2000);
    }

    stopMonitoring() {
        if (this.memoryUpdateInterval) {
            clearInterval(this.memoryUpdateInterval);
        }
    }

    updateMemoryUsage() {
        const memoryInfo = tf.memory();
        const memoryElement = document.getElementById('memoryUsage');
        
        if (memoryElement) {
            const memoryMB = (memoryInfo.numBytes / 1024 / 1024).toFixed(2);
            const tensors = memoryInfo.numTensors;
            memoryElement.textContent = `${memoryMB} MB | ${tensors} tensors`;
        }
    }

    updateInferenceTime(time) {
        const timeElement = document.getElementById('inferenceTime');
        if (timeElement) {
            timeElement.textContent = `${time.toFixed(2)} ms`;
        }
    }

    updateModelStatus(status) {
        const statusElement = document.getElementById('modelStatus');
        if (statusElement) {
            statusElement.textContent = status;
        }
    }
}