function [imdsTrain, imdsVal, imdsTest, clases_elegidas] = datosMariposas()
%% Prepara los datos de las mariposas para las dos redes (CNN propia y transfer learning)
% Devuelve los datastores de Train (70%), Validacion (15%) y Test (15%) con 10 clases.
% Hay que ejecutarlo desde la carpeta Mariposas (las rutas son relativas a ella).

% Cargamos los datos de train desde el csv, el de test no lo usaremos
% ya que no tiene etiquetas
datos_train = readtable("../archive/Training_set.csv");

clases = unique(datos_train.label);
num_clases = length(clases);

% Calculamos el balanceo de clases (cuantas imagenes hay de cada una de las 75)
numeros_clases = zeros(num_clases, 1);
for i = 1:num_clases
    numeros_clases(i) = sum(strcmp(clases{i}, datos_train.label));
end

% Nos quedamos con 10 clases: unas con muchas imagenes y otras con pocas
clases_elegidas = {'MOURNING CLOAK', 'SLEEPY ORANGE', 'ATALA', 'ORANGE TIP', 'MONARCH', ...
                   'CABBAGE WHITE', 'ADONIS', 'PEACOCK', 'BLUE MORPHO', 'WOOD SATYR'};

% Mostramos cuantas imagenes tiene cada clase elegida
for i = 1:length(clases_elegidas)
    n = numeros_clases(strcmp(clases, clases_elegidas{i}));
    fprintf('%-16s %d imagenes\n', clases_elegidas{i}, n);
end

% Filtramos la tabla: solo las filas de las clases elegidas
filas = ismember(datos_train.label, clases_elegidas);
datos = datos_train(filas, :);

% Creamos el datastore con la ruta completa de cada imagen
rutas = fullfile("../archive/train", datos.filename);
imds = imageDatastore(rutas);

% Las etiquetas no vienen de las carpetas (todas las imagenes estan juntas),
% asi que las ponemos a mano a partir del csv
imds.Labels = categorical(datos.label);

% Definimos los grupos Train (70%), Validacion (15%), Test (15%)
% Fijamos la semilla para que el reparto sea siempre el mismo en las dos redes
rng(42);
[imdsTrain, imdsVal, imdsTest] = splitEachLabel(imds, 0.7, 0.15, 'randomize');

end
