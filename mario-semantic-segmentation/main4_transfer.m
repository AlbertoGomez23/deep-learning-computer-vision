%% Segmentación con red preentrenada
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

%% Aumento de datos
% Solo volteo horizontal y traslación: en el juego nunca hay nada girado
augmenter = imageDataAugmenter( ...
    'RandXReflection', true, ...          % voltear horizontalmente
    'RandXTranslation', [-10 10], ...     % desplazar en x (píxeles)
    'RandYTranslation', [-10 10]);        % desplazar en y

%% Datastores que juntan cada imagen con su máscara
dsTrain = pixelLabelImageDatastore(imdsTrain, pxdsTrain, 'DataAugmentation', augmenter);
dsVal   = pixelLabelImageDatastore(imdsVal, pxdsVal);    % el aumento es solo en train

%% Creamos la red, usaremos DeepLabv3+: El porque en el informe
imagen = readimage(imdsTrain, 1);
tam = size(imagen);    % 240 x 272 x 3
numClases = numel(clases);

lgraph = deeplabv3plusLayers(tam, numClases, 'resnet50');

% Poner nuestra capa de salida con los pesos
pxLayer = pixelClassificationLayer('Name','labels','ClassNames', tbl.Name, 'ClassWeights', pesos);
lgraph = replaceLayer(lgraph, 'classification', pxLayer);


%% Opciones de entrenamiento
% Con 7000 imagenes y lotes de 4, cada epoca son 1750 iteraciones
options = trainingOptions('sgdm', ...
    'InitialLearnRate', 1e-3, ...       % mas pequeña que en la FCN: el codificador ya esta entrenado
    'MaxEpochs', 3, ...                 % parte de una red entrenada, deberia converger rapido
    'MiniBatchSize', 4, ...             % la red es mucho mas grande y no cabe mas en la GPU
    'Shuffle', 'every-epoch', ...
    'ValidationData', dsVal, ...
    'ValidationFrequency', 400, ...     % cada 400 iteraciones (unas 4 veces por epoca)
    'ValidationPatience', 5, ...        % early stopping
    'Verbose', false, ...
    'ExecutionEnvironment', 'gpu', ...
    'Plots', 'training-progress');

%% Entrenamiento
net = trainNetwork(dsTrain, lgraph, options);
guardado = true;
if guardado
    save(fullfile(pwd,'redes/MarioDeepLab'),'net')
end

%% Evaluacion sobre el conjunto de test
% semanticseg segmenta todas las imagenes de test y guarda las mascaras predichas
carpetaPred = fullfile(tempdir, 'predMarioDeepLab');
if ~exist(carpetaPred, 'dir')
    mkdir(carpetaPred);
end
pxdsPred = semanticseg(imdsTest, net, 'WriteLocation', carpetaPred, 'MiniBatchSize', 4);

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

%% Ejemplos de segmentacion (las mismas imagenes de test que en main3)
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
exportgraphics(f, 'figuras/ejemplos_transfer.png', 'Resolution', 200);
