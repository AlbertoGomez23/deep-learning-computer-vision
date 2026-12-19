%% Entrena una red cnn para resolver un problema de clasificación con la base de datos sportimages.zip

clear all
close all
clc

% Creamos el datastore (contiene la referencia a un total de 1000 imagenes, 1000 por cada digito)
digitDatasetPath = 'sportimages';
imds = imageDatastore(digitDatasetPath,...
                    'IncludeSubfolders',true,...
                    'LabelSource','foldernames');

% Mostramos uno de ellos
% i = 8375;    
% imshow(imds.Files{i});                % Muestra la imagen, dada su posicion en el disco
% title(imds.Labels(i),'FontSize',15);  % Muestra la Etiqueta de la imagen

   
% Definimos los grupos Train (70%), Validacion(10%),Test(20%) 
[imdsTrain,imdsVal,imdsTest]  = splitEachLabel(imds,0.7,0.1,'randomize');           % Divide el datastore en dos

% ¿Cómo leemos una imagen?
img = readimage(imds,1);

% Redimensionamos todas las imágenes a un mismo tamaño
tam = [32 32];                                    % tamaño al que redimensionamos
imdsTrain_r = augmentedImageDatastore(tam, imdsTrain, 'ColorPreprocessing', 'gray2rgb');
imdsVal_r = augmentedImageDatastore(tam, imdsVal, 'ColorPreprocessing', 'gray2rgb');
imdsTest_r = augmentedImageDatastore(tam, imdsTest, 'ColorPreprocessing', 'gray2rgb');

% Definimos la arquitectura de la red
[M,N] = size(img);
layers = [
    imageInputLayer([32 32 3])
    
    
    convolution2dLayer(3,8,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2); % 16x16x8
    
    convolution2dLayer(3,16,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2) % 8x8x16
    
    convolution2dLayer(3,32,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2) % 4x4x32

    fullyConnectedLayer(10)
    softmaxLayer
    classificationLayer];

% Muestra la red 
%analyzeNetwork(net)

% Training Options
options = trainingOptions('sgdm', ...     %  Descenso de gradiente estocástico con momento
    'InitialLearnRate',0.01, ...
    'MaxEpochs',4, ...
    'Shuffle','every-epoch', ...
    'ValidationData',imdsVal_r, ...
    'ValidationFrequency',30, ...
    'ExecutionEnvironment','gpu', ...
    'Verbose',false, ...
    'Plots','training-progress');

% Entrenamos la red
train=true;
if train
    net = trainNetwork(imdsTrain_r,layers,options);
    save(fullfile(pwd,'sportimagesNet'),'net')
else
    load(fullfile(pwd,'sportimagesNet'),'net')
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
