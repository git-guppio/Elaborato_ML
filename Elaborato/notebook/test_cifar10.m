% Prova dei tempi di addestramento su CIFAR-10 in MATLAB Online
%
% Confronta due reti:
%   1) MLP: la rete multistrato vista a lezione (256 e 128 neuroni, ReLU)
%   2) CNN: una piccola rete convoluzionale
%
% Con addestramentoCompleto = false misura una prova breve e stima il tempo
% totale. Con true addestra su tutte le immagini e calcola l'accuratezza.
%
% Richiede il Deep Learning Toolbox.

clear; close all;
rng(1);

% parametri
% -------------------------------------------------------------------------
addestramentoCompleto = false;
nEpoche = 10;
miniBatch = 64;
nProva = 10000;     % immagini usate nella prova breve (al massimo 10000)
% -------------------------------------------------------------------------

if isempty(which('trainNetwork'))
    error('Deep Learning Toolbox non disponibile con questa licenza.');
end
fprintf('Core CPU disponibili: %d\n',feature('numcores'));

% scarica CIFAR-10 (circa 175 MB) nella cartella temporanea
% -------------------------------------------------------------------------
cartella = fullfile(tempdir,'cifar-10-batches-mat');
if ~isfile(fullfile(cartella,'test_batch.mat'))
    fprintf('Scarico CIFAR-10...\n');
    archivio = fullfile(tempdir,'cifar-10-matlab.tar.gz');
    websave(archivio,'https://www.cs.toronto.edu/~kriz/cifar-10-matlab.tar.gz', ...
        weboptions('Timeout',600));
    untar(archivio,tempdir);
end
% -------------------------------------------------------------------------

% leggi le immagini
% -------------------------------------------------------------------------
if addestramentoCompleto
    nFile = 5;
else
    nFile = 1;
end
XTrain = zeros(32,32,3,10000*nFile,'single');
YTrain = zeros(10000*nFile,1);
for i = 1:nFile
    pos = (i-1)*10000 + (1:10000);
    [XTrain(:,:,:,pos),YTrain(pos)] = leggiBatch(fullfile(cartella,sprintf('data_batch_%d.mat',i)));
end
[XTest,YTest] = leggiBatch(fullfile(cartella,'test_batch.mat'));

info = load(fullfile(cartella,'batches.meta.mat'));
nomi = info.label_names;
YTrain = categorical(YTrain,0:9,nomi);
YTest = categorical(YTest,0:9,nomi);

figure;
imshow(imtile(XTrain(:,:,:,1:40),'GridSize',[4 10]));
title('Esempi da CIFAR-10');
drawnow;
% -------------------------------------------------------------------------

% definisci le due reti
% -------------------------------------------------------------------------
reti(1).nome = 'MLP';
reti(1).layers = [featureInputLayer(32*32*3)
                  fullyConnectedLayer(256)
                  reluLayer
                  fullyConnectedLayer(128)
                  reluLayer
                  fullyConnectedLayer(10)
                  softmaxLayer
                  classificationLayer];

reti(2).nome = 'CNN';
reti(2).layers = [imageInputLayer([32 32 3],'Normalization','none')
                  convolution2dLayer(3,16,'Padding','same')
                  reluLayer
                  maxPooling2dLayer(2,'Stride',2)
                  convolution2dLayer(3,32,'Padding','same')
                  reluLayer
                  maxPooling2dLayer(2,'Stride',2)
                  convolution2dLayer(3,64,'Padding','same')
                  reluLayer
                  fullyConnectedLayer(10)
                  softmaxLayer
                  classificationLayer];
% -------------------------------------------------------------------------

% addestra e misura i tempi
% -------------------------------------------------------------------------
for r = 1:numel(reti)

    if addestramentoCompleto

        opzioni = trainingOptions('sgdm','MiniBatchSize',miniBatch, ...
            'MaxEpochs',nEpoche,'Plots','training-progress','Verbose',0);
        ingresso = preparaIngresso(XTrain,reti(r).nome);
        t = tic;
        net = trainNetwork(ingresso,YTrain,reti(r).layers,opzioni);
        secondi = toc(t);

        accTrain = mean(classify(net,ingresso)==YTrain);
        accTest = mean(classify(net,preparaIngresso(XTest,reti(r).nome))==YTest);
        fprintf('%s: %.1f minuti, accuratezza training %.2f%%, test %.2f%%\n', ...
            reti(r).nome,secondi/60,100*accTrain,100*accTest);

    else

        opzioni = trainingOptions('sgdm','MiniBatchSize',miniBatch, ...
            'MaxEpochs',1,'Plots','none','Verbose',0);

        % primo avvio, non misurato: il caricamento iniziale falserebbe i tempi
        avvio = 1:10*miniBatch;
        trainNetwork(preparaIngresso(XTrain(:,:,:,avvio),reti(r).nome), ...
            YTrain(avvio),reti(r).layers,opzioni);

        ingresso = preparaIngresso(XTrain(:,:,:,1:nProva),reti(r).nome);
        t = tic;
        trainNetwork(ingresso,YTrain(1:nProva),reti(r).layers,opzioni);
        secondi = toc(t);

        perIterazione = secondi/floor(nProva/miniBatch);
        stima = perIterazione*floor(50000/miniBatch)*nEpoche;
        fprintf('%s: prova %.1f s, stima per %d epoche su 50000 immagini: %.1f minuti\n', ...
            reti(r).nome,secondi,nEpoche,stima/60);

    end

end
% -------------------------------------------------------------------------

function [X,Y] = leggiBatch(nomeFile)
    % ogni riga contiene 3072 valori: prima il rosso, poi il verde e il blu,
    % memorizzati per righe; permute rimette righe e colonne in ordine
    S = load(nomeFile);
    X = permute(reshape(S.data',32,32,3,[]),[2 1 3 4]);
    X = single(X)/255;
    Y = double(S.labels);
end

function X = preparaIngresso(X,nome)
    % la MLP riceve una riga per immagine, la CNN le immagini cosi' come sono
    if strcmp(nome,'MLP')
        X = reshape(X,[],size(X,4))';
    end
end
