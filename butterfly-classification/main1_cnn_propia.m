% CNN para clasificar el dataset Butterfly Image Classification
clear all
close all
clc

%% Cargamos de datos con la función que desarrollamos Train (70%), Validacion (15%), Test (15%)
[imdsTrain, imdsVal, imdsTest, clases_elegidas] = datosMariposas();
   
%% Análisis de balanceo
img = readimage(imdsTrain, 1);
tam = size(img); % Tamaño de una imagen         

% Se calcula un peso por clase: más peso a las clases con pocas imágenes. 
% Así, equivocarse en WOOD SATYR "cuesta más" que equivocarse en MOURNING CLOAK.
tbl = countEachLabel(imdsTrain);
frecuencia = tbl.Count / sum(tbl.Count);
pesos = median(frecuencia) ./ frecuencia;     % clases raras -> peso > 1

% Relacion entre la clase con mas imagenes y la que menos
ratio = max(tbl.Count) / min(tbl.Count);
fprintf('Clase mayor / clase menor: %.2f\n', ratio);

% Grafico de barras con el numero de imagenes por clase
% f = figure;
% theme(f, 'light');                       % fondo blanco para el informe
% bar(tbl.Count)
% xticks(1:height(tbl));
% xticklabels(string(tbl.Label));
% xtickangle(45)
% ylabel('Número de imágenes')
% title('Imágenes por clase en el conjunto de entrenamiento')
% yline(mean(tbl.Count), '--r', 'Media');  % linea con la media para ver que clases estan por debajo
% grid on
% exportgraphics(f, 'figuras/balanceo_mariposas.png', 'Resolution', 200);

%% Aumento de datos: transformaciones aleatorias en cada época
augmenter = imageDataAugmenter( ...
    'RandXReflection', true, ...          % voltear horizontalmente
    'RandRotation', [-20 20], ...         % girar entre -20 y 20 grados
    'RandXTranslation', [-10 10], ...     % desplazar en x (píxeles)
    'RandYTranslation', [-10 10], ...     % desplazar en y
    'RandScale', [0.9 1.1]);              % hacer zoom de 0.9 a 1.1

imdsTrain_r = augmentedImageDatastore(tam, imdsTrain, 'ColorPreprocessing', 'gray2rgb', 'DataAugmentation', augmenter);
imdsVal_r = augmentedImageDatastore(tam, imdsVal, 'ColorPreprocessing', 'gray2rgb'); % El aumento de datos es solo en train
imdsTest_r = augmentedImageDatastore(tam, imdsTest, 'ColorPreprocessing', 'gray2rgb');


%% Arquitectura de la red 
[M,N] = size(img);
layers = [
    imageInputLayer([tam(1:2) 3]) % Imagen de tamaño 224 x 224 x 3
    
     % Capa convolucional 1 (3x3x3x8): 8 filtros 3x3x3
    convolution2dLayer(3,8,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2); % 112x112x8
    
    % Capa convolucional 2 (3x3x3x8): 16 filtros 3x3x3
    convolution2dLayer(3,16,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2) % 56x56x16
    
    % Capa convolucional 3 (3x3x3x8): 32 filtros 3x3x3
    convolution2dLayer(3,32,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2) % 28x28x32

    % Capa convolucional 4 (3x3x3x64): 64 filtros 3x3x3
    convolution2dLayer(3,64,'Padding','same')
    batchNormalizationLayer
    reluLayer
    
    maxPooling2dLayer(2,'Stride',2) % 14x14x64

    % Capa convolucional 5 (3x3x3x128): 128 filtros 3x3x3
    convolution2dLayer(3,128,'Padding','same')
    batchNormalizationLayer
    reluLayer

    % globalAveragePooling2dLayer      % 14x14x128 -> 1x1x128 (media de cada mapa)
    maxPooling2dLayer(2,'Stride',2) % 7x7x128
    

    % Capa full connected
    fullyConnectedLayer(10) % 10 neuronas
    softmaxLayer % 
    classificationLayer('Classes', tbl.Label, 'ClassWeights', pesos)];

% Muestra la red 
%analyzeNetwork(net)

% Training Options
options = trainingOptions('sgdm', ...     %  Stochastic Gradient Descent with Momentum
    'InitialLearnRate',0.01, ...
    'MaxEpochs',30, ...
    'MiniBatchSize', 32, ... % Actualizamos pesos cada 32 imágenes
    'Shuffle','every-epoch', ...
    'ValidationData',imdsVal_r, ...
    'ValidationFrequency',10, ...
    'ValidationPatience', 5, ... % Si en 5 validaciones no mejoramos paramos el entrenamiento
    'Verbose',false, ...
    'Plots','training-progress');

% Entrenamos la red
train=true;
if train
    net = trainNetwork(imdsTrain_r,layers,options);
    save(fullfile(pwd,'redes/MariposasNet'),'net')
else
    load(fullfile(pwd,'redes/MariposasNet'),'net')
end
% Analizamos la red con los datos de test
YPred = classify(net,imdsTest_r);
YTest = imdsTest.Labels;
accuracy = sum(YPred == YTest)/numel(YTest)*100

% Mostramos la matriz de confusión
figure
C = confusionmat(YTest,YPred);
confusionchart(C);

% Precision, recall y F1 de cada clase a partir de la matriz de confusion
TP = diag(C);
precision = TP ./ sum(C,1)';   % de lo que predice como clase k, cuánto acierta
recall    = TP ./ sum(C,2);    % de lo que es clase k, cuánto encuentra
F1        = 2*precision.*recall ./ (precision + recall);
table(categories(YTest), precision, recall, F1)

%% Varias ejecuciones con semillas distintas
% Una sola ejecucion depende de la suerte (pesos iniciales, orden de los lotes
% y transformaciones del augmentation). Repetimos el entrenamiento 5 veces con
% semillas distintas y damos la media y la desviacion tipica.
% El reparto de los datos no cambia (rng(42) dentro de datosMariposas).
repeticiones = true;
if repeticiones
    semillas = 1:5;
    acc_rep = zeros(length(semillas), 1);
    F1_rep  = zeros(length(semillas), 1);

    % Mismas opciones que antes, pero sin la ventana de la grafica
    options_rep = trainingOptions('sgdm', ...
        'InitialLearnRate',0.01, ...
        'MaxEpochs',30, ...
        'MiniBatchSize', 32, ...
        'Shuffle','every-epoch', ...
        'ValidationData',imdsVal_r, ...
        'ValidationFrequency',10, ...
        'ValidationPatience', 5, ...
        'Verbose',false, ...
        'Plots','none');

    for i = 1:length(semillas)
        rng(semillas(i));   % cambia los pesos iniciales y el orden de los lotes
        net_i = trainNetwork(imdsTrain_r, layers, options_rep);
        YPred_i = classify(net_i, imdsTest_r);

        % Accuracy y F1 medio de esta ejecucion
        acc_rep(i) = sum(YPred_i == YTest)/numel(YTest)*100;
        C_i = confusionmat(YTest, YPred_i);
        TP_i = diag(C_i);
        precision_i = TP_i ./ sum(C_i,1)';
        recall_i    = TP_i ./ sum(C_i,2);
        F1_rep(i)   = mean(2*precision_i.*recall_i ./ (precision_i + recall_i), 'omitnan');

        fprintf('Ejecucion %d (semilla %d): accuracy = %.2f%%, F1 medio = %.3f\n', ...
            i, semillas(i), acc_rep(i), F1_rep(i));
    end

    fprintf('\nAccuracy test: %.2f +- %.2f %%\n', mean(acc_rep), std(acc_rep));
    fprintf('F1 medio:      %.3f +- %.3f\n', mean(F1_rep), std(F1_rep));
end

%Miramos algunos ejemplos
% figure
% for i=1:5
%     ind = 1+fix(length(YPred)*rand(1));
%     A=readimage(imdsTest,ind);
%     imagesc(A);title(YPred(ind),'FontSize',15);
%     colormap gray;axis equal
%     pause(2)
% end
