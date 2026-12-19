%% Uso de CV-5 para la CNN de mariposas
clear all, close all, clc;

% Cargamos los datos
[imdsTrain, imdsVal, imdsTest, clases_elegidas] = datosMariposas();

% Juntar todas las imágenes en un único datastore
imds = imageDatastore([imdsTrain.Files; imdsVal.Files; imdsTest.Files]);
imds.Labels = [imdsTrain.Labels; imdsVal.Labels; imdsTest.Labels];

img = readimage(imds, 1);
tam = size(img); % Tamaño de una imagen

% Crear los 5 folds con cvpartition
k = 5;
rng(42);
cv = cvpartition(imds.Labels, 'KFold', k); % Al pasarle las etiquetas, el reparto es estratificado: cada fold tiene la misma proporción de cada clase. Importante porque las clases están desbalanceadas.

% Aumento de datos (el mismo que en main1)
augmenter = imageDataAugmenter( ...
    'RandXReflection', true, ...
    'RandRotation', [-20 20], ...
    'RandXTranslation', [-10 10], ...
    'RandYTranslation', [-10 10], ...
    'RandScale', [0.9 1.1]);

% Aqui guardamos los resultados de cada fold
acc_cv = zeros(k, 1);
F1_cv  = zeros(k, 1);

% bucle
for i = 1:k
    % Indices de las imagenes de este fold
    idx_train = find(training(cv, i));   % 80% de las imagenes
    idx_test  = find(test(cv, i));       % 20% de las imagenes

    imdsTrainCV = subset(imds, idx_train);
    imdsTestCV  = subset(imds, idx_test);

    % Del 80% de entrenamiento sacamos la validacion (para el early stopping)
    [imdsTrainCV, imdsValCV] = splitEachLabel(imdsTrainCV, 0.85, 'randomize');

    % Pesos de las clases con el train de este fold
    tbl = countEachLabel(imdsTrainCV);
    frecuencia = tbl.Count / sum(tbl.Count);
    pesos = median(frecuencia) ./ frecuencia;

    % Datastores (el aumento de datos solo en train)
    imdsTrain_r = augmentedImageDatastore(tam, imdsTrainCV, 'ColorPreprocessing', 'gray2rgb', 'DataAugmentation', augmenter);
    imdsVal_r   = augmentedImageDatastore(tam, imdsValCV, 'ColorPreprocessing', 'gray2rgb');
    imdsTest_r  = augmentedImageDatastore(tam, imdsTestCV, 'ColorPreprocessing', 'gray2rgb');

    % Misma red que en main1
    layers = [
        imageInputLayer([tam(1:2) 3])

        convolution2dLayer(3,8,'Padding','same')
        batchNormalizationLayer
        reluLayer
        maxPooling2dLayer(2,'Stride',2)

        convolution2dLayer(3,16,'Padding','same')
        batchNormalizationLayer
        reluLayer
        maxPooling2dLayer(2,'Stride',2)

        convolution2dLayer(3,32,'Padding','same')
        batchNormalizationLayer
        reluLayer
        maxPooling2dLayer(2,'Stride',2)

        convolution2dLayer(3,64,'Padding','same')
        batchNormalizationLayer
        reluLayer
        maxPooling2dLayer(2,'Stride',2)

        convolution2dLayer(3,128,'Padding','same')
        batchNormalizationLayer
        reluLayer
        maxPooling2dLayer(2,'Stride',2)

        fullyConnectedLayer(10)
        softmaxLayer
        classificationLayer('Classes', tbl.Label, 'ClassWeights', pesos)];

    % Mismas opciones que en main1, sin grafica
    options = trainingOptions('sgdm', ...
        'InitialLearnRate',0.01, ...
        'MaxEpochs',30, ...
        'MiniBatchSize', 32, ...
        'Shuffle','every-epoch', ...
        'ValidationData',imdsVal_r, ...
        'ValidationFrequency',10, ...
        'ValidationPatience', 5, ...
        'Verbose',false, ...
        'Plots','none', ...
        'ExecutionEnvironment','gpu');   % entrenamos con la GPU

    % Entrenamos y evaluamos con el test de este fold
    rng(i);
    net = trainNetwork(imdsTrain_r, layers, options);
    YPred = classify(net, imdsTest_r);
    YTest = imdsTestCV.Labels;

    acc_cv(i) = sum(YPred == YTest)/numel(YTest)*100;

    % F1 medio (igual que en main1)
    C = confusionmat(YTest, YPred);
    TP = diag(C);
    precision = TP ./ sum(C,1)';
    recall    = TP ./ sum(C,2);
    F1_cv(i)  = mean(2*precision.*recall ./ (precision + recall), 'omitnan');

    fprintf('Fold %d: accuracy = %.2f%%, F1 medio = %.3f\n', i, acc_cv(i), F1_cv(i));
end

% Resultado final: media y desviacion de los 5 folds
fprintf('\nAccuracy CV-5: %.2f +- %.2f %%\n', mean(acc_cv), std(acc_cv));
fprintf('F1 medio CV-5: %.3f +- %.3f\n', mean(F1_cv), std(F1_cv));
