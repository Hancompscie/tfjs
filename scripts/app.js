class ImageClassifierApp {
    constructor() {
        this.modelManager = new ModelManager();
        this.performanceMonitor = new PerformanceMonitor();
        this.isCameraActive = false;
        this.stream = null;
        this.initializeApp();
    }

    async initializeApp() {
        try {
            this.bindEvents();
            await this.loadModel();
            this.performanceMonitor.startMonitoring();
        } catch (error) {
            console.error('App initialization failed:', error);
        }
    }

    bindEvents() {
        document.getElementById('uploadBtn').addEventListener('click', () => {
            document.getElementById('imageUpload').click();
        });

        document.getElementById('imageUpload').addEventListener('change', (e) => {
            this.handleImageUpload(e);
        });

        document.getElementById('cameraBtn').addEventListener('click', () => {
            this.startCamera();
        });

        document.getElementById('classifyBtn').addEventListener('click', () => {
            this.classifyCurrentImage();
        });

        document.getElementById('captureBtn').addEventListener('click', () => {
            this.captureFromCamera();
        });

        document.getElementById('stopCameraBtn').addEventListener('click', () => {
            this.stopCamera();
        });

        document.getElementById('trainBtn').addEventListener('click', () => {
            this.startCustomTraining();
        });
    }

    async loadModel() {
        try {
            this.performanceMonitor.updateModelStatus('Loading...');
            await this.modelManager.loadMobileNet();
            this.performanceMonitor.updateModelStatus('MobileNet v2 Loaded');
            document.getElementById('classifyBtn').disabled = false;
        } catch (error) {
            this.performanceMonitor.updateModelStatus('Load Failed');
            console.error('Model loading error:', error);
        }
    }

    handleImageUpload(event) {
        const file = event.target.files[0];
        if (!file) return;

        const reader = new FileReader();
        reader.onload = (e) => {
            const previewImage = document.getElementById('previewImage');
            previewImage.src = e.target.result;
            previewImage.hidden = false;
            document.getElementById('webcam').hidden = true;
            document.getElementById('canvas').hidden = true;
            
            this.stopCamera();
        };
        reader.readAsDataURL(file);
    }

    async startCamera() {
        try {
            this.stream = await navigator.mediaDevices.getUserMedia({ 
                video: { width: 640, height: 480 } 
            });
            
            const webcam = document.getElementById('webcam');
            webcam.srcObject = this.stream;
            webcam.hidden = false;
            
            document.getElementById('previewImage').hidden = true;
            document.getElementById('canvas').hidden = true;
            document.getElementById('captureBtn').hidden = false;
            document.getElementById('stopCameraBtn').hidden = false;
            document.getElementById('classifyBtn').disabled = true;
            
            this.isCameraActive = true;
        } catch (error) {
            console.error('Camera error:', error);
            alert('Cannot access camera: ' + error.message);
        }
    }

    stopCamera() {
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.stream = null;
        }
        
        document.getElementById('webcam').hidden = true;
        document.getElementById('captureBtn').hidden = true;
        document.getElementById('stopCameraBtn').hidden = true;
        document.getElementById('classifyBtn').disabled = false;
        this.isCameraActive = false;
    }

    captureFromCamera() {
        const webcam = document.getElementById('webcam');
        const canvas = document.getElementById('canvas');
        const context = canvas.getContext('2d');
        
        canvas.width = webcam.videoWidth;
        canvas.height = webcam.videoHeight;
        context.drawImage(webcam, 0, 0, canvas.width, canvas.height);
        
        const previewImage = document.getElementById('previewImage');
        previewImage.src = canvas.toDataURL('image/png');
        previewImage.hidden = false;
        canvas.hidden = true;
        
        document.getElementById('classifyBtn').disabled = false;
    }

    async classifyCurrentImage() {
        const previewImage = document.getElementById('previewImage');
        if (!previewImage.src || previewImage.hidden) {
            alert('Please upload or capture an image first');
            return;
        }

        try {
            document.getElementById('classifyBtn').disabled = true;
            
            const result = await this.modelManager.classifyImage(previewImage);
            
            this.displayPredictions(result.predictions);
            this.performanceMonitor.updateInferenceTime(result.inferenceTime);
            
            await this.enhanceWithFeatureExtraction(previewImage);
            
        } catch (error) {
            console.error('Classification error:', error);
            alert('Classification failed: ' + error.message);
        } finally {
            document.getElementById('classifyBtn').disabled = false;
        }
    }

    displayPredictions(predictions) {
        const predictionsContainer = document.getElementById('predictions');
        predictionsContainer.innerHTML = '';

        predictions.forEach((pred, index) => {
            const confidencePercent = (pred.probability * 100).toFixed(2);
            const predictionElement = document.createElement('div');
            predictionElement.className = 'prediction-item';
            predictionElement.innerHTML = `
                <span class="class-name">${index + 1}. ${pred.className}</span>
                <div class="confidence-bar">
                    <div class="confidence-fill" style="width: ${confidencePercent}%"></div>
                </div>
                <span class="confidence-value">${confidencePercent}%</span>
            `;
            predictionsContainer.appendChild(predictionElement);
        });
    }

    async enhanceWithFeatureExtraction(imageElement) {
        try {
            const features = await this.modelManager.extractFeatures(imageElement);
            const featureArray = await features.data();
            
            const featureStats = {
                mean: tf.mean(features).dataSync()[0],
                std: tf.std(features).dataSync()[0],
                max: tf.max(features).dataSync()[0],
                min: tf.min(features).dataSync()[0]
            };
            
            features.dispose();
            
            console.log('Feature extraction completed:', featureStats);
        } catch (error) {
            console.error('Feature extraction error:', error);
        }
    }

    async startCustomTraining() {
        try {
            const epochs = parseInt(document.getElementById('epochs').value) || 50;
            const batchSize = parseInt(document.getElementById('batchSize').value) || 32;
            const learningRate = parseFloat(document.getElementById('learningRate').value) || 0.001;

            document.getElementById('trainBtn').disabled = true;
            
            const syntheticData = ImageProcessor.createSyntheticData(1000, [224, 224, 3], 10);
            
            await this.modelManager.trainCustomModel(
                syntheticData.images,
                syntheticData.labels,
                epochs,
                batchSize
            );
            
            alert('Custom training completed successfully!');
            
            syntheticData.images.dispose();
            syntheticData.labels.dispose();
            
        } catch (error) {
            console.error('Training error:', error);
            alert('Training failed: ' + error.message);
        } finally {
            document.getElementById('trainBtn').disabled = false;
        }
    }

    dispose() {
        this.modelManager.dispose();
        this.performanceMonitor.stopMonitoring();
        this.stopCamera();
    }
}

document.addEventListener('DOMContentLoaded', () => {
    window.app = new ImageClassifierApp();
});

window.addEventListener('beforeunload', () => {
    if (window.app) {
        window.app.dispose();
    }
    tf.disposeVariables();
});