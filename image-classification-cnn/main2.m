%% Entrena una red cnn para resolver un problema de clasificación con la base de datos objetos.zip

clear all
close all
clc

% Creamos el datastore (contiene la referencia a un total de 1000 imagenes, 1000 por cada digito)
digitDatasetPath = 'objetos';
imds = imageDatastore(digitDatasetPath,...
                    'IncludeSubfolders',true,...
                    'LabelSource','foldernames');

% Mostramos uno de ellos
% i = 8375;    
% imshow(imds.Files{i});                % Muestra la imagen, dada su posicion en el disco
% title(imds.Labels(i),'FontSize',15);  % Muestra la Etiqueta de la imagen

%rng(1) % 80% acc
%rng(2);
%rng(3); % 80% acc
rng(31)
% Definimos los grupos Train (70%), Validacion(10%),Test(20%) 
[imdsTrain,imdsVal,imdsTest]  = splitEachLabel(imds,0.7,0.1,'randomize');           % Divide el datastore en dos

% ¿Cómo leemos una imagen?
img = readimage(imds,1);

% Redimensionamos todas las imágenes a un mismo tamaño

tam = [256 256];                                    % tamaño al que redimensionamos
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

% Definimos la arquitectura de la red
[M,N] = size(img);
layers = [
    imageInputLayer([256 256 3])
    
    
    convolution2dLayer(3,8,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2); % 128x128x8
    
    convolution2dLayer(3,16,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2) % 64x64x16
    
    convolution2dLayer(3,32,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2) % 32x32x32

    convolution2dLayer(3,64,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2) % 16x16x64

    convolution2dLayer(3,128,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2) % 8x8x128

    fullyConnectedLayer(5)
    softmaxLayer
    classificationLayer];

% Muestra la red 
%analyzeNetwork(net)

% Training Options
options = trainingOptions('sgdm', ...     %  Stochastic Gradient Descent with Momentum
    'InitialLearnRate',0.01, ...
    'MiniBatchSize', 8, ...
    'Shuffle','every-epoch', ...
    'ValidationData',imdsVal_r, ...
    'ValidationFrequency',5, ...
    'ExecutionEnvironment','gpu', ...
    'Verbose',false, ...
    'Plots','training-progress');

% Entrenamos la red
train=true;
if train
    net = trainNetwork(imdsTrain_r,layers,options);
    save(fullfile(pwd,'objetosNet'),'net')
else
    load(fullfile(pwd,'objetosNet'),'net')
end
% Analizamos la red con los datos de test
YPred = classify(net,imdsTest_r);
YTest = imdsTest.Labels;
accuracy = sum(YPred == YTest)/numel(YTest)*100

% Mostramos la matriz de confusión
figure
C = confusionmat(YTest,YPred);
confusionchart(C);

%Miramos algunos ejemplos
figure
for i=1:50
    ind = 1+fix(length(YPred)*rand(1));
    A=readimage(imdsTest,ind);
    imagesc(A);title(YPred(ind),'FontSize',15);
    colormap gray;axis equal
    pause(2)
end

% Sin aumentar el dataset el resultado  no es tan bueno, al aumentarlo
% mejora bastante