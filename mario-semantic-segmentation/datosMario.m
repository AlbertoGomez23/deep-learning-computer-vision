function [imdsTrain, imdsVal, imdsTest, pxdsTrain, pxdsVal, pxdsTest, clases] = datosMario() 
    % Al igual que datosMariposas, esta función nos devolvera ya los datos
    % para comenzar a trabajar con ellos.

    % 1. Creamos un datastore con las imágenes
    imds = imageDatastore('../dataset_mario/PNG');

    % 2. Nombres de las clases y su número en la máscara 
    % 0 Fondo, 1 Suelo (suelo y tuberías), 2 Ladrillo, 3 Bloque "?", 4 Enemigo, 5 Mario
    clases = [
        "Fondo",
        "Suelo",
        "Ladrillo",
        "Bloque",
        "Enemigo",
        "Mario"
        ];
    pixelLabelID=[0 ... % Fondo
              1 ... % Suelo
              2 ... % Ladrillo
              3 ... % Bloque "?"
              4 ... % Enemigo
              5 ... % Mario
              ]; 
    % 3. Creamos el datastore de las etiquetas
    pxds = pixelLabelDatastore('../dataset_mario/Labels', clases, pixelLabelID);

    % 4. Fijar la semilla y desordenar los índices de las 10000 imágenes (randperm)
    % y usaremos un 70% para entrenar, 15% para val y 15% para test
    rng(42);
    numFiles = numel(imds.Files);
    
    shuffledIndices = randperm(numFiles); % Índices aleatorios
    
    trainingIdx = shuffledIndices(1:round(0.7*numFiles));
    valIdx = shuffledIndices(round(0.7*numFiles)+1:round(0.7*numFiles)+round(0.15*numFiles));
    testIdx = shuffledIndices(round(0.7*numFiles)+round(0.15*numFiles)+1:end);

    % 5. Creamos los datastores
    trainingImages = imds.Files(trainingIdx);
    valImages = imds.Files(valIdx);
    testImages = imds.Files(testIdx);
    imdsTrain = imageDatastore(trainingImages);
    imdsVal = imageDatastore(valImages);
    imdsTest = imageDatastore(testImages);


    trainingLabels = pxds.Files(trainingIdx);
    valLabels = pxds.Files(valIdx);
    testLabels = pxds.Files(testIdx);
    pxdsTrain = pixelLabelDatastore(trainingLabels, clases, pixelLabelID);
    pxdsVal = pixelLabelDatastore(valLabels, clases, pixelLabelID);
    pxdsTest = pixelLabelDatastore(testLabels, clases, pixelLabelID);
          
end