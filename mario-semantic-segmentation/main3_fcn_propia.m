%% Segmentación con red propia
clear all, close all, clc;

%% Cargamos de datos con la función que desarrollamos Train (70%), Validacion (15%), Test (15%)
[imdsTrain, imdsVal, imdsTest, pxdsTrain, pxdsVal, pxdsTest, clases] = datosMario();

%% Análisis de balanceo
tbl = countEachLabel(pxdsTrain);    % píxeles de cada clase
frecuencia = tbl.PixelCount ./ tbl.ImagePixelCount;
pesos = median(frecuencia) ./ frecuencia;

% Relacion entre la clase con mas pixeles y la que menos
ratio = max(tbl.PixelCount) / min(tbl.PixelCount);
fprintf('Clase mayor / clase menor: %.2f\n', ratio);

% Grafico de barras con el numero de imagenes por clase
% f = figure;
% theme(f, 'light');                       % fondo blanco para el informe
% bar(tbl.PixelCount)
% xticks(1:height(tbl));
% xticklabels(string(tbl.Name));
% xtickangle(45)
% ylabel('Número de píxeles')
% title('Píxeles por clase en el conjunto de entrenamiento')
% yline(mean(tbl.PixelCount), '--r', 'Media');  % linea con la media para ver que clases estan por debajo
% grid on
% exportgraphics(f, 'figuras/balanceo_mario.png', 'Resolution', 200);


%% Aumento de datos
% Solo volteo horizontal y traslación: en el juego nunca hay nada girado
augmenter = imageDataAugmenter( ...
    'RandXReflection', true, ...          % voltear horizontalmente
    'RandXTranslation', [-10 10], ...     % desplazar en x (píxeles)
    'RandYTranslation', [-10 10]);        % desplazar en y

%% Datastores que juntan cada imagen con su máscara
dsTrain = pixelLabelImageDatastore(imdsTrain, pxdsTrain, 'DataAugmentation', augmenter);
dsVal   = pixelLabelImageDatastore(imdsVal, pxdsVal);    % el aumento es solo en train

%% Arquitectura de la red: codificador + decodificador (FCN)
imagen = readimage(imdsTrain, 1);
tam = size(imagen);    % 240 x 272 x 3
numClases = numel(clases);

% Capa de salida (Con los pesos que calculamos previamente)
pxLayer = pixelClassificationLayer('Name','labels','ClassNames', tbl.Name, 'ClassWeights', pesos);

layers = [
    % Capa de entrada
    imageInputLayer(tam) % 240 x 272 x 3

    % ****** Codificador: reduce la imagen y aprende QUE hay ******
    % Capa convolucional 1: 16 filtros 3x3x3
    convolution2dLayer(3,16,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2) % 120 x 136 x 16
    
    % Capa convolucional 2: 32 filtros 3x3x16
    convolution2dLayer(3,32,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2) % 60 x 68 x 32
    
    % Capa convolucional 3: 64 filtros 3x3x32
    convolution2dLayer(3,64,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2) % 30 x 34 x 64

    % Capa convolucional 4 (centro): 128 filtros 3x3x64, sin pooling
    convolution2dLayer(3,128,'Padding','same')
    batchNormalizationLayer
    reluLayer                       % 30 x 34 x 128

    % ****** Decodificador: vuelve a agrandar la imagen y dice DONDE esta cada cosa ******
    % Convolucion traspuesta 1: filtros 4x4, stride 2 -> duplica alto y ancho
    transposedConv2dLayer(4,64,'Stride',2,'Cropping','same')
    batchNormalizationLayer
    reluLayer                       % 60 x 68 x 64

    % Convolucion traspuesta 2
    transposedConv2dLayer(4,32,'Stride',2,'Cropping','same')
    batchNormalizationLayer
    reluLayer                       % 120 x 136 x 32

    % Convolucion traspuesta 3
    transposedConv2dLayer(4,16,'Stride',2,'Cropping','same')
    batchNormalizationLayer
    reluLayer                       % 240 x 272 x 16

    % ****** Clasificacion de cada pixel ******
    % Convolucion 1x1 con un filtro por clase: 6 valores para cada pixel
    convolution2dLayer(1,numClases) % 240 x 272 x 6
    softmaxLayer                    % probabilidades de cada clase en cada pixel
    pxLayer
    ];

%% Opciones de entrenamiento
% Con 7000 imagenes y lotes de 8, cada epoca son 875 iteraciones
options = trainingOptions('sgdm', ...
    'InitialLearnRate', 0.01, ...
    'MaxEpochs', 5, ...                 % pocas para la primera prueba
    'MiniBatchSize', 8, ...             % cada imagen ocupa mucha memoria
    'Shuffle', 'every-epoch', ...
    'ValidationData', dsVal, ...
    'ValidationFrequency', 200, ...     % cada 200 iteraciones (unas 4 veces por epoca)
    'ValidationPatience', 5, ...        % early stopping
    'Verbose', false, ...
    'ExecutionEnvironment', 'gpu', ...
    'Plots', 'training-progress');

%% Entrenamiento
net = trainNetwork(dsTrain, layers, options);
guardado = true;
if guardado
    save(fullfile(pwd,'redes/MarioFCN'),'net')
end

%% Evaluacion sobre el conjunto de test
% semanticseg segmenta todas las imagenes de test y guarda las mascaras predichas
carpetaPred = fullfile(tempdir, 'predMario');
if ~exist(carpetaPred, 'dir')
    mkdir(carpetaPred);
end
pxdsPred = semanticseg(imdsTest, net, 'WriteLocation', carpetaPred, 'MiniBatchSize', 8);

% Compara las mascaras predichas con las reales
metricas = evaluateSemanticSegmentation(pxdsPred, pxdsTest);
metricas.DataSetMetrics      % accuracy global, accuracy media, IoU media...
metricas.ClassMetrics        % accuracy e IoU de cada clase

% Dice de cada clase a partir de la matriz de confusion (filas: real, columnas: predicha)
C = table2array(metricas.ConfusionMatrix);
TP = diag(C);
FP = sum(C,1)' - TP;         % pixeles de otras clases que la red pone en esta
FN = sum(C,2) - TP;          % pixeles de esta clase que la red pone en otra
Dice = 2*TP ./ (2*TP + FP + FN);
IoU  = metricas.ClassMetrics.IoU;
table(tbl.Name, IoU, Dice, 'VariableNames', {'Clase','IoU','Dice'})

%% Ejemplos de segmentacion
% Mismos colores que las mascaras de la carpeta Segmentation
cmap = [0 0 0        % Fondo: negro
        0 0 1        % Suelo: azul
        0.5 0.5 0    % Ladrillo: oliva
        0 1 0        % Bloque "?": verde
        1 0 0        % Enemigo: rojo
        1 1 0];      % Mario: amarillo

f = figure;
theme(f, 'light');
ejemplos = [1 2 3];
for i = 1:numel(ejemplos)
    I = readimage(imdsTest, ejemplos(i));
    Creal = readimage(pxdsTest, ejemplos(i));
    Cpred = semanticseg(I, net);

    subplot(numel(ejemplos), 3, 3*(i-1)+1), imshow(I), title('Imagen')
    subplot(numel(ejemplos), 3, 3*(i-1)+2), imshow(label2rgb(double(Creal), cmap, 'w')), title('Máscara real')
    subplot(numel(ejemplos), 3, 3*(i-1)+3), imshow(label2rgb(double(Cpred), cmap, 'w')), title('Predicción')
end
exportgraphics(f, 'figuras/ejemplos_fcn_propia.png', 'Resolution', 200);
