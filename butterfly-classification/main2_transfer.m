% CNN para clasificar el dataset Butterfly Image Classification
clear all
close all
clc

%% Cargamos de datos con la función que desarrollamos Train (70%), Validacion (15%), Test (15%)
[imdsTrain, imdsVal, imdsTest, clases_elegidas] = datosMariposas();
% im = readimage(imdsTrain, 1);
tam = [224 224];
% Se calcula un peso por clase: más peso a las clases con pocas imágenes. 
% Así, equivocarse en WOOD SATYR "cuesta más" que equivocarse en MOURNING CLOAK.
tbl = countEachLabel(imdsTrain);
frecuencia = tbl.Count / sum(tbl.Count);
pesos = median(frecuencia) ./ frecuencia;     % clases raras -> peso > 1

% Relacion entre la clase con mas imagenes y la que menos
ratio = max(tbl.Count) / min(tbl.Count);
fprintf('Clase mayor / clase menor: %.2f\n', ratio);

% Aumento de datos: transformaciones aleatorias en cada época
augmenter = imageDataAugmenter( ...
    'RandXReflection', true, ...          % voltear horizontalmente
    'RandRotation', [-20 20], ...         % girar entre -20 y 20 grados
    'RandXTranslation', [-10 10], ...     % desplazar en x (píxeles)
    'RandYTranslation', [-10 10], ...     % desplazar en y
    'RandScale', [0.9 1.1]);              % hacer zoom de 0.9 a 1.1

imdsTrain_r = augmentedImageDatastore(tam, imdsTrain, 'ColorPreprocessing', 'gray2rgb', 'DataAugmentation', augmenter);
imdsVal_r = augmentedImageDatastore(tam, imdsVal, 'ColorPreprocessing', 'gray2rgb'); % El aumento de datos es solo en train
imdsTest_r = augmentedImageDatastore(tam, imdsTest, 'ColorPreprocessing', 'gray2rgb');

%% Cargamos la red preentrenada
net = resnet50;

% analyzeNetwork(net) % El tamaño de la entrada que espera la red es que de
% nuestras imagenes, luego no hace falta modificarlo

%% 3. Cambiar las capas finales

lgraph = layerGraph(net);   % la red como un "grafo" de capas que se puede modificar
% Cambiamos fc1000 (1000 neuronas) por una de 10 neuronas: una por clase
lgraph = replaceLayer(lgraph, 'fc1000', fullyConnectedLayer(10, 'Name', 'fc_nueva', ...
    'WeightLearnRateFactor', 10, 'BiasLearnRateFactor', 10));

% Cambiamos la capa de clasificación ()
lgraph = replaceLayer(lgraph, 'ClassificationLayer_fc1000', ...
    classificationLayer('Name', 'salida_nueva', 'Classes', tbl.Label, 'ClassWeights', pesos));


%% 4. Opciones y entrenamiento 
options = trainingOptions('sgdm', ...
    'InitialLearnRate', 1e-4, ...      % pequeña: no queremos estropear lo que ya sabe
    'MaxEpochs', 5, ...                % con pocas épocas basta    
    'MiniBatchSize', 16, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', imdsVal_r, ...   
    'ValidationFrequency', 5, ...
    'ValidationPatience', 5, ...
    'Verbose', false, ...
    'ExecutionEnvironment', 'gpu', ...
    'Plots', 'training-progress');
netTL = trainNetwork(imdsTrain_r, lgraph, options);
guardado = true;
if guardado    
    save(fullfile(pwd,'redes/MariposasTransferNet'),'netTL') % Guardamos la red entrenada
end
%% 5. Evaluar
YPred = classify(netTL, imdsTest_r);
YTest = imdsTest.Labels;
accuracy = mean(YPred == imdsTest.Labels) * 100
confusionchart(imdsTest.Labels, YPred);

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