%% Entrena una red cnn a partir de una previamente preentrenada (googlenet, vgg16,...) con la base de datos objetos.zip
clear all, close all, clc;

%% 1. Datos
% Creamos el datastore
petDatasetPath = 'objetos';
imds = imageDatastore(petDatasetPath, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');

%imds = splitEachLabel(imds, 2000, 'randomized');   % 2000 por clase para probar

% Mostramos una de las imágenes
% i = 5000;
% figure; imshow(imds.Files{i});
% title(imds.Labels(i), 'FontSize', 15);
% pause

% Definimos los grupos de Train (70%), Validacion(10%),Test(20%) 
[imdsTrain, imdsVal, imdsTest] = splitEachLabel(imds, 0.6, 0.2, 0.2, 'randomized');

%% 2. Cargamos la red preentrenada
net = squeezenet;
tam = net.Layers(1).InputSize(1:2);   % SqueezeNet espera imágenes de 227x227x3
%analyzeNetwork(net)                   % para ver sus capas

% Redimensionamos todas las imágenes a un mismo tamaño
% Aumento de datos: transformaciones aleatorias en cada época
augmenter = imageDataAugmenter( ...
    'RandXReflection', true, ...          % voltear horizontalmente
    'RandRotation', [-20 20], ...         % girar entre -20 y 20 grados
    'RandXTranslation', [-10 10], ...     % desplazar en x (píxeles)
    'RandYTranslation', [-10 10], ...     % desplazar en y
    'RandScale', [0.9 1.1]);              % hacer zoom de 0.9 a 1.1

imdsTrain_r = augmentedImageDatastore(tam, imdsTrain, ...
    'ColorPreprocessing', 'gray2rgb', ...
    'DataAugmentation', augmenter);
imdsVal_r = augmentedImageDatastore(tam, imdsVal, 'ColorPreprocessing', 'gray2rgb');
imdsTest_r = augmentedImageDatastore(tam, imdsTest, 'ColorPreprocessing', 'gray2rgb');

%% 3. Cambiar las capas finales

lgraph = layerGraph(net);   % la red como un "grafo" de capas que se puede modificar
% Cambiamos conv10 (1000 filtros) por una de 5 filtros: una por clase
lgraph = replaceLayer(lgraph, 'conv10', convolution2dLayer(1, 5, 'Name', 'conv_nueva', ...
    'WeightLearnRateFactor', 10, 'BiasLearnRateFactor', 10));

% Cambiamos la capa de clasificación (tenía las 1000 clases de ImageNet)
lgraph = replaceLayer(lgraph, 'ClassificationLayer_predictions', classificationLayer('Name', 'salida_nueva'));



%% 4. Opciones y entrenamiento 
options = trainingOptions('sgdm', ...
    'InitialLearnRate', 1e-4, ...      % pequeña: no queremos estropear lo que ya sabe
    'MaxEpochs', 10, ...                % con pocas épocas basta
    'MiniBatchSize', 8, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', imdsVal_r, ...
    'ValidationFrequency', 5, ...
    'ExecutionEnvironment','gpu', ...
    'Verbose', false, ...
    'Plots', 'training-progress');
rng(0);
netTL = trainNetwork(imdsTrain_r, lgraph, options);

%% 5. Evaluar
YPred = classify(netTL, imdsTest_r);
accuracy = mean(YPred == imdsTest.Labels) * 100
confusionchart(imdsTest.Labels, YPred);

