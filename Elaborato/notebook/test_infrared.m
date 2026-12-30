% Prova di tre modelli su InfraredSolarModules in MATLAB Online
%
% Due problemi:
%   A) binario: modulo sano oppure con anomalia
%   B) 7 classi bilanciate: No-Anomaly e le sei anomalie piu' numerose
% Tre modelli: regressione logistica, rete multistrato (MLP), CNN.
%
% I dati sono divisi in training (70%), validation (15%) e test (15%).
% Il test set viene solo messo da parte: in questa prova non si usa, per
% poterlo impiegare una sola volta nella valutazione finale.
%
% Richiede il Deep Learning Toolbox.

clear; close all;
rng(1);

% parametri
% -------------------------------------------------------------------------
miniBatch = 64;
nEpocheBinario = 10;
nEpoche7 = 30;      % meno immagini, quindi servono piu' epoche
classi7 = {'No-Anomaly','Cell','Vegetation','Diode','Cell-Multi','Shadowing','Cracking'};
% -------------------------------------------------------------------------

% scarica (circa 15 MB) ed estrai nella cartella temporanea
% -------------------------------------------------------------------------
cartella = fullfile(tempdir,'InfraredSolarModules');
completato = fullfile(tempdir,'infrared_estratto.txt');
if ~isfile(completato)
    fprintf('Scarico ed estraggo InfraredSolarModules...\n');
    archivio = fullfile(tempdir,'infrared.zip');
    websave(archivio,['https://raw.githubusercontent.com/RaptorMaps/' ...
        'InfraredSolarModules/master/2020-02-14_InfraredSolarModules.zip'], ...
        weboptions('Timeout',300));
    unzip(archivio,tempdir);
    fclose(fopen(completato,'w'));
end
% -------------------------------------------------------------------------

% leggi immagini ed etichette
% -------------------------------------------------------------------------
fprintf('Leggo le immagini...\n');
meta = struct2cell(jsondecode(fileread(fullfile(cartella,'module_metadata.json'))));
n = numel(meta);
X = zeros(40,24,1,n,'uint8');
etichette = cell(n,1);
for i = 1:n
    X(:,:,1,i) = imread(fullfile(cartella,meta{i}.image_filepath));
    etichette{i} = meta{i}.anomaly_class;
end
% -------------------------------------------------------------------------

% togli i duplicati: una sola copia se le etichette coincidono, nessuna se
% la stessa immagine ha etichette diverse
% -------------------------------------------------------------------------
[~,~,gruppo] = unique(reshape(X,[],n)','rows');
[~,~,codice] = unique(etichette);
minimo = accumarray(gruppo,codice,[],@min);
massimo = accumarray(gruppo,codice,[],@max);
[~,prima] = unique(gruppo,'stable');
tieni = false(n,1);
tieni(prima) = true;
tieni = tieni & minimo(gruppo)==massimo(gruppo);
X = X(:,:,:,tieni);
etichette = etichette(tieni);
n = numel(etichette);
fprintf('Immagini dopo la rimozione dei duplicati: %d\n',n);
% -------------------------------------------------------------------------

% dividi i dati mantenendo le proporzioni delle 12 classi
% -------------------------------------------------------------------------
parte = zeros(n,1);     % 1 = training, 2 = validation, 3 = test
nomi = unique(etichette);
for c = 1:numel(nomi)
    idx = find(strcmp(etichette,nomi{c}));
    idx = idx(randperm(numel(idx)));
    nTr = floor(0.70*numel(idx));
    nVal = floor(0.15*numel(idx));
    parte(idx(1:nTr)) = 1;
    parte(idx(nTr+1:nTr+nVal)) = 2;
    parte(idx(nTr+nVal+1:end)) = 3;
end
fprintf('Training %d, validation %d, test %d (non usato)\n', ...
    sum(parte==1),sum(parte==2),sum(parte==3));

% standardizza con media e deviazione standard del solo training set
X = single(X)/255;
valoriTraining = X(:,:,:,parte==1);
media = mean(valoriTraining(:));
deviazione = std(valoriTraining(:));
X = (X-media)/deviazione;
clear valoriTraining
% -------------------------------------------------------------------------

% problema A: binario
% -------------------------------------------------------------------------
yBin = repmat({'Anomalia'},n,1);
yBin(strcmp(etichette,'No-Anomaly')) = {'Sano'};
yBin = categorical(yBin,{'Sano','Anomalia'});
risBin = confronta(X,yBin,find(parte==1),find(parte==2),nEpocheBinario,miniBatch,'binario');
% -------------------------------------------------------------------------

% problema B: 7 classi con lo stesso numero di immagini
% -------------------------------------------------------------------------
y7 = categorical(etichette,classi7);    % le altre classi restano non definite
idxTr = bilancia(y7,find(parte==1));
idxVal = bilancia(y7,find(parte==2));
ris7 = confronta(X,y7,idxTr,idxVal,nEpoche7,miniBatch,'7 classi');
% -------------------------------------------------------------------------

fprintf('\n===== RISULTATI =====\n');
disp([risBin; ris7]);


function idx = bilancia(y,candidati)
    % sceglie a caso lo stesso numero di campioni per ogni classe
    nomi = categories(y);
    k = min(countcats(y(candidati)));
    idx = [];
    for c = 1:numel(nomi)
        ic = candidati(y(candidati)==nomi{c});
        ic = ic(randperm(numel(ic)));
        idx = [idx; ic(1:k)]; %#ok<AGROW>
    end
end

function ris = confronta(X,y,idxTr,idxVal,nEpoche,miniBatch,problema)
    % addestra i tre modelli e misura l'accuratezza su training e validation
    nClassi = numel(categories(y));
    nPixel = size(X,1)*size(X,2);
    fprintf('\nProblema %s: %d immagini di training, %d di validation\n', ...
        problema,numel(idxTr),numel(idxVal));

    modelli = {'Logistica','MLP','CNN'};
    reti = cell(3,1);
    reti{1} = [featureInputLayer(nPixel)
               fullyConnectedLayer(nClassi)
               softmaxLayer
               classificationLayer];
    reti{2} = [featureInputLayer(nPixel)
               fullyConnectedLayer(256)
               reluLayer
               fullyConnectedLayer(128)
               reluLayer
               fullyConnectedLayer(nClassi)
               softmaxLayer
               classificationLayer];
    reti{3} = [imageInputLayer([size(X,1) size(X,2) 1],'Normalization','none')
               convolution2dLayer(3,16,'Padding','same')
               reluLayer
               maxPooling2dLayer(2,'Stride',2)
               convolution2dLayer(3,32,'Padding','same')
               reluLayer
               maxPooling2dLayer(2,'Stride',2)
               convolution2dLayer(3,64,'Padding','same')
               reluLayer
               fullyConnectedLayer(nClassi)
               softmaxLayer
               classificationLayer];

    opzioni = trainingOptions('sgdm','MiniBatchSize',miniBatch, ...
        'MaxEpochs',nEpoche,'Shuffle','every-epoch','Plots','none','Verbose',0);

    minuti = zeros(3,1);
    accTraining = zeros(3,1);
    accValidation = zeros(3,1);
    for r = 1:3
        XTr = X(:,:,:,idxTr);
        XVal = X(:,:,:,idxVal);
        if r < 3    % logistica e MLP ricevono una riga per immagine
            XTr = reshape(XTr,nPixel,[])';
            XVal = reshape(XVal,nPixel,[])';
        end
        t = tic;
        net = trainNetwork(XTr,y(idxTr),reti{r},opzioni);
        minuti(r) = toc(t)/60;
        predTr = classify(net,XTr);
        predVal = classify(net,XVal);
        accTraining(r) = 100*mean(predTr==y(idxTr));
        accValidation(r) = 100*mean(predVal==y(idxVal));
        fprintf('%-10s %.1f minuti, training %.2f%%, validation %.2f%%\n', ...
            modelli{r},minuti(r),accTraining(r),accValidation(r));
    end

    % dettaglio per classe della CNN (ultimo modello addestrato)
    fprintf('CNN, percentuale riconosciuta per classe (validation):\n');
    nomi = categories(y);
    for c = 1:nClassi
        ic = y(idxVal)==nomi{c};
        fprintf('  %-12s %.1f%%\n',nomi{c},100*mean(predVal(ic)==nomi{c}));
    end
    figure;
    confusionchart(y(idxVal),predVal,'Title',['CNN, ' problema ' (validation)']);
    drawnow;

    ris = table(repmat({problema},3,1),modelli',minuti,accTraining,accValidation, ...
        'VariableNames',{'Problema','Modello','Minuti','Training','Validation'});
end
