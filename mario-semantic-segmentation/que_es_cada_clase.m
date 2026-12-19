%% Este script nos sirve para saber que clase es cada píxel de las etiquetas
clear all;
close all;
clc;

% Leemos una imagen
I = imread('../dataset_mario/PNG/100.png');
% Leemos una etiqueta
L = imread('../dataset_mario/Labels/100.png');

for i = 0:5
    figure
    subplot(1,2,1), imshow(I), title('Imagen')
    subplot(1,2,2), imshow(L == i), title(sprintf('Píxeles con valor a %d.', i))
end
