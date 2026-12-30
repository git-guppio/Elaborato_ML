function dati = prepara_dati()
% PREPARA_DATI  Scarica, legge, pulisce e divide InfraredSolarModules.
%
% Restituisce una struttura con i campi:
%   XSviluppo, ySviluppo, classeSviluppo   85% dei dati
%   XTest, yTest, classeTest               15% dei dati
%
% dove, indicando con N il numero di immagini:
%   X       immagini, matrice 40 x 24 x 1 x N di interi tra 0 e 255
%   y       etichetta binaria: 'Sano' oppure 'Anomalia'
%   classe  etichetta originale, una tra 12 classi
%
% PERCHE' UNA FUNZIONE SEPARATA?
% La cross validation e la valutazione finale devono usare la stessa
% divisione dei dati. Se la divisione cambiasse, alcune immagini di test
% potrebbero essere gia' state usate per scegliere i parametri. Con una sola
% funzione, che parte sempre dallo stesso seme casuale, questo non accade.

%% 1. Scaricamento
% I file vanno nella cartella temporanea, per non occupare MATLAB Drive.
% Il file "completato" viene creato solo alla fine dell'estrazione: se lo
% scaricamento si interrompe, la volta successiva riparte da capo.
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

%% 2. Lettura di immagini ed etichette
% Il file JSON associa a ogni immagine il suo percorso e la sua classe.
fprintf('Leggo le immagini...\n');
meta = struct2cell(jsondecode(fileread(fullfile(cartella,'module_metadata.json'))));
n = numel(meta);
X = zeros(40,24,1,n,'uint8');   % altezza x larghezza x canali x immagini
classe = cell(n,1);
for i = 1:n
    X(:,:,1,i) = imread(fullfile(cartella,meta{i}.image_filepath));
    classe{i} = meta{i}.anomaly_class;
end

%% 3. Rimozione dei duplicati
% Il dataset contiene alcune immagini identiche. Se una copia finisse nel
% training set e l'altra nel test set, il modello sarebbe valutato su
% un'immagine gia' vista e l'accuratezza risulterebbe troppo ottimistica.
%   - copie con la stessa etichetta: se ne tiene una sola;
%   - copie con etichette diverse: si tolgono tutte, perche' non sappiamo
%     quale etichetta sia corretta.

% Ogni immagine diventa una riga; "gruppo" e' uguale per immagini identiche.
[~,~,gruppo] = unique(reshape(X,[],n)','rows');

% Ogni classe diventa un numero. In un gruppo le etichette coincidono se e
% solo se il numero piu' piccolo e' uguale al piu' grande.
[~,~,codice] = unique(classe);
minimo = accumarray(gruppo,codice,[],@min);
massimo = accumarray(gruppo,codice,[],@max);

[~,prima] = unique(gruppo,'stable');    % prima immagine di ogni gruppo
tieni = false(n,1);
tieni(prima) = true;
tieni = tieni & minimo(gruppo)==massimo(gruppo);

X = X(:,:,:,tieni);
classe = classe(tieni);
n = numel(classe);

%% 4. Etichetta binaria
y = repmat({'Anomalia'},n,1);
y(strcmp(classe,'No-Anomaly')) = {'Sano'};
y = categorical(y,{'Sano','Anomalia'});

%% 5. Separazione del test set
% La divisione e' STRATIFICATA: si divide ciascuna delle 12 classi con le
% stesse proporzioni. Cosi' anche le anomalie rare (la meno frequente ha 175
% immagini) sono presenti sia nei dati di sviluppo sia nel test set.
%
% Le quote 70% + 15% sono le stesse di test_infrared.m: il test set e'
% quindi lo stesso che in quella prova era stato messo da parte.
%
% Il seme fissa la sequenza dei numeri casuali: a ogni esecuzione si ottiene
% la stessa divisione, quindi i risultati sono riproducibili.
rng(1);
sviluppo = false(n,1);
nomi = unique(classe);
for c = 1:numel(nomi)
    idx = find(strcmp(classe,nomi{c}));     % immagini della classe c
    idx = idx(randperm(numel(idx)));        % in ordine casuale
    nSviluppo = floor(0.70*numel(idx)) + floor(0.15*numel(idx));
    sviluppo(idx(1:nSviluppo)) = true;
end

dati.XSviluppo = X(:,:,:,sviluppo);
dati.ySviluppo = y(sviluppo);
dati.classeSviluppo = classe(sviluppo);
dati.XTest = X(:,:,:,~sviluppo);
dati.yTest = y(~sviluppo);
dati.classeTest = classe(~sviluppo);

fprintf('Immagini: %d, di cui %d di sviluppo e %d di test\n', ...
    n,sum(sviluppo),sum(~sviluppo));
end
