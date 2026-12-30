% CROSS VALIDATION SUL PROBLEMA BINARIO (modulo sano o con anomalia)
%
% OBIETTIVO
% Scegliere i parametri che l'addestramento non puo' determinare da solo:
%   - lambda, il peso della regolarizzazione L2;
%   - la struttura delle reti: numero di strati e loro ampiezza.
% I pesi w si trovano minimizzando la funzione obiettivo sul training set.
% lambda e la struttura vanno invece fissati prima, e non si possono
% scegliere guardando l'errore di training: vincerebbe quasi sempre il
% modello piu' complesso, anche quando va in overfitting.
%
% METODO: K-FOLD CROSS VALIDATION
% I dati di sviluppo si dividono in K parti (fold). Per ogni combinazione di
% parametri si addestra il modello K volte: ogni volta un fold diverso fa da
% validation set e gli altri K-1 da training set. Con K = 5:
%
%   giro 1:  [VAL] [ tr] [ tr] [ tr] [ tr]
%   giro 2:  [ tr] [VAL] [ tr] [ tr] [ tr]
%   giro 3:  [ tr] [ tr] [VAL] [ tr] [ tr]
%   giro 4:  [ tr] [ tr] [ tr] [VAL] [ tr]
%   giro 5:  [ tr] [ tr] [ tr] [ tr] [VAL]
%
% Il punteggio della combinazione e' la media delle K accuratezze di
% validation. Rispetto a un solo validation set, il risultato dipende meno
% da quali immagini vi sono finite per caso.
%
% Il TEST SET non viene mai usato qui: servira' una sola volta, alla fine.
%
% COME SI USA
%   1) Con provaRapida = true si controlla in poco tempo che tutto funzioni.
%      Le accuratezze ottenute in questo modo NON sono significative.
%   2) Con provaRapida = false si esegue la cross validation vera. I
%      risultati vengono salvati dopo ogni addestramento: se la sessione si
%      interrompe, basta rilanciare lo script e riprende da dove era.
%
% Richiede prepara_dati.m nella stessa cartella e il Deep Learning Toolbox.

clear; close all;
cronometro = tic;           % misura il tempo totale di questa esecuzione

%% 1. IMPOSTAZIONI

provaRapida = false;

if provaRapida
    K = 2;                  % numero di fold
    nEpoche = 1;            % passaggi completi sul training set
    nomeFile = 'cv_prova';
else
    K = 5;
    nEpoche = 10;
    nomeFile = 'cv_binario';
end

% Parametri dell'addestramento tenuti fissi, come nel codice del docente.
% Includerli nella griglia moltiplicherebbe il numero di addestramenti.
miniBatch = 64;             % campioni usati per stimare il gradiente
passo = 0.01;               % passo iniziale (learning rate)

%% 2. GRIGLIA DEI PARAMETRI
% Si provano tutte le combinazioni dei valori elencati. I valori di lambda
% crescono di un fattore 10 perche' all'inizio interessa l'ordine di
% grandezza. Se il migliore fosse un estremo della griglia, converrebbe
% aggiungere altri valori da quella parte.
%
% "ampiezza" indica i neuroni del primo strato nascosto (MLP) o i filtri del
% primo strato convoluzionale (CNN); da li' si ricavano gli altri strati
% (vedi la funzione costruisciRete in fondo).

griglia = struct('modello',{},'lambda',{},'strati',{},'ampiezza',{});

% Regressione logistica: non ha strati nascosti, si sceglie solo lambda
for lambda = [0 1e-4 1e-3 1e-2 1e-1]
    griglia(end+1) = struct('modello',"Logistica",'lambda',lambda, ...
        'strati',0,'ampiezza',0); %#ok<SAGROW>
end

% MLP: 3 x 2 x 3 = 18 terne (strati, ampiezza, lambda)
for strati = [2 3 4]
    for ampiezza = [128 256]
        for lambda = [1e-4 1e-3 1e-2]
            griglia(end+1) = struct('modello',"MLP",'lambda',lambda, ...
                'strati',strati,'ampiezza',ampiezza); %#ok<SAGROW>
        end
    end
end

% CNN: 2 x 2 x 3 = 12 terne (strati, ampiezza, lambda)
for strati = [2 3]
    for ampiezza = [16 32]
        for lambda = [1e-4 1e-3 1e-2]
            griglia(end+1) = struct('modello',"CNN",'lambda',lambda, ...
                'strati',strati,'ampiezza',ampiezza); %#ok<SAGROW>
        end
    end
end

nComb = numel(griglia);
fprintf('%d combinazioni x %d fold = %d addestramenti\n',nComb,K,nComb*K);

%% 3. DATI

dati = prepara_dati();
X = dati.XSviluppo;
y = dati.ySviluppo;
classe = dati.classeSviluppo;
clear dati                  % il test set esce dalla memoria: non serve qui

if provaRapida              % bastano poche immagini per controllare il codice
    scelte = randperm(numel(y),2000);
    X = X(:,:,:,scelte);
    y = y(scelte);
    classe = classe(scelte);
end

%% 4. DIVISIONE IN FOLD
% fold(i) e' il numero, da 1 a K, del fold a cui appartiene l'immagine i.
% Anche qui la divisione e' stratificata: le immagini di ogni classe si
% mescolano e si distribuiscono a rotazione (1,2,...,K,1,2,...).
%
% I fold si creano UNA SOLA VOLTA, fuori dal ciclo sulle combinazioni: tutte
% devono essere confrontate sugli stessi dati, altrimenti una potrebbe
% vincere solo perche' le sono capitate immagini piu' facili.

rng(2);
fold = zeros(numel(y),1);
nomi = unique(classe);
for c = 1:numel(nomi)
    idx = find(strcmp(classe,nomi{c}));
    idx = idx(randperm(numel(idx)));
    fold(idx) = mod(0:numel(idx)-1,K) + 1;
end

%% 5. PREPARAZIONE O RIPRESA DEI RISULTATI
% Una riga per combinazione e una colonna per fold. NaN significa "ancora da
% calcolare".

accTraining = nan(nComb,K);     % accuratezza sui dati di addestramento
accValidation = nan(nComb,K);   % accuratezza sul fold di validation
anomalieTrovate = nan(nComb,K); % quota di anomalie riconosciute (validation)
minuti = nan(nComb,K);          % durata del solo addestramento

% Tempo totale: comprende anche lettura dei dati, preparazione dei fold e
% valutazione. Se lo script viene ripreso dopo un'interruzione, si somma al
% tempo delle esecuzioni precedenti (la pausa non viene contata).
minutiTotali = 0;

impostazioni = struct('K',K,'nEpoche',nEpoche,'miniBatch',miniBatch,'passo',passo);
if isfile([nomeFile '.mat'])
    s = load([nomeFile '.mat']);
    % si riprende solo se griglia e impostazioni non sono cambiate
    if isequal(s.griglia,griglia) && isequal(s.impostazioni,impostazioni)
        accTraining = s.accTraining;
        accValidation = s.accValidation;
        anomalieTrovate = s.anomalieTrovate;
        minuti = s.minuti;
        if isfield(s,'minutiTotali')
            minutiTotali = s.minutiTotali;
        else    % file creato prima che il tempo totale venisse registrato
            minutiTotali = sum(minuti(:),'omitnan');
        end
        fprintf('Riprendo: %d addestramenti gia'' svolti\n',sum(~isnan(accValidation(:))));
    else
        error(['%s.mat contiene risultati ottenuti con altre impostazioni: ' ...
            'rinominalo o eliminalo prima di continuare.'],nomeFile);
    end
end

minutiPrecedenti = minutiTotali;    % 0 se si parte da capo

%% 6. CROSS VALIDATION

for j = 1:nComb                 % ciclo sulle combinazioni di parametri

    g = griglia(j);

    for k = 1:K                 % ciclo sui fold

        if ~isnan(accValidation(j,k))
            continue            % gia' calcolato prima di un'interruzione
        end

        % 6a. Il fold k fa da validation set, tutti gli altri da training set
        inTraining = fold ~= k;
        XTr = single(X(:,:,:,inTraining))/255;      % pixel tra 0 e 1
        XVal = single(X(:,:,:,~inTraining))/255;
        yTr = y(inTraining);
        yVal = y(~inTraining);

        % 6b. Standardizzazione: media 0 e deviazione standard 1.
        % Media e deviazione si calcolano SOLO sul training set e si
        % applicano anche al validation set. Calcolarle su tutti i dati
        % farebbe entrare nell'addestramento informazioni sul validation set.
        media = mean(XTr(:));
        deviazione = std(XTr(:));
        XTr = (XTr-media)/deviazione;
        XVal = (XVal-media)/deviazione;

        % 6c. Logistica e MLP ricevono ogni immagine come vettore riga di
        % 40*24 = 960 pixel. La CNN riceve invece l'immagine intera, perche'
        % i filtri sfruttano la vicinanza tra i pixel.
        if g.modello ~= "CNN"
            XTr = reshape(XTr,40*24,[])';
            XVal = reshape(XVal,40*24,[])';
        end

        % 6d. Opzioni di addestramento.
        % 'sgdm' e' il gradiente stocastico con momentum. MATLAB minimizza
        %     rischio empirico + lambda * (1/2)*||w||^2
        % con w i pesi della rete (i bias non sono regolarizzati). Nella
        % relazione la formula e' senza il fattore 1/2: il lambda della
        % relazione corrisponde quindi a meta' di quello usato qui.
        opzioni = trainingOptions('sgdm', ...
            'InitialLearnRate',passo, ...
            'L2Regularization',g.lambda, ...
            'MiniBatchSize',miniBatch, ...
            'MaxEpochs',nEpoche, ...
            'Shuffle','every-epoch', ... % rimescola i campioni a ogni epoca
            'Plots','none','Verbose',0);

        % 6e. Addestramento. Il seme dipende solo dal fold: i risultati non
        % cambiano se lo script viene interrotto e poi ripreso.
        rng(100+k);
        t = tic;
        net = trainNetwork(XTr,yTr,costruisciRete(g),opzioni);
        durata = toc(t)/60;

        % 6f. Valutazione. Il confronto tra training e validation dice se il
        % modello va in overfitting (training molto migliore) o in
        % underfitting (entrambe basse).
        predTr = classify(net,XTr,'MiniBatchSize',512);
        predVal = classify(net,XVal,'MiniBatchSize',512);
        accTraining(j,k) = 100*mean(predTr==yTr);
        anomalieTrovate(j,k) = 100*mean(predVal(yVal=='Anomalia')=='Anomalia');
        minuti(j,k) = durata;
        accValidation(j,k) = 100*mean(predVal==yVal);

        % 6g. Salvataggio, per poter riprendere dopo un'interruzione
        minutiTotali = minutiPrecedenti + toc(cronometro)/60;
        save([nomeFile '.mat'],'griglia','impostazioni','accTraining', ...
            'accValidation','anomalieTrovate','minuti','minutiTotali');
    end

    fprintf(['%2d/%d  %-9s strati %d, ampiezza %3d, lambda %-6g  ' ...
        'validation %.2f%% (+/- %.2f), %.1f minuti, trascorsi %.1f\n'], ...
        j,nComb,g.modello,g.strati,g.ampiezza,g.lambda, ...
        mean(accValidation(j,:)),std(accValidation(j,:)), ...
        sum(minuti(j,:)),minutiTotali);
end

%% 7. TABELLA DEI RISULTATI
% Media sui K fold (mean(...,2) calcola la media lungo le righe). La
% deviazione standard indica quanto il risultato cambia da un fold
% all'altro: differenze tra combinazioni molto piu' piccole di questo valore
% non vanno considerate significative.

risultati = table([griglia.modello]',[griglia.strati]',[griglia.ampiezza]', ...
    [griglia.lambda]',mean(accTraining,2),mean(accValidation,2), ...
    std(accValidation,0,2),mean(anomalieTrovate,2),sum(minuti,2), ...
    'VariableNames',{'Modello','Strati','Ampiezza','Lambda','Training', ...
    'Validation','DevStd','AnomalieTrovate','Minuti'});
writetable(risultati,[nomeFile '.csv']);

%% 8. SCELTA DEI PARAMETRI
% Per ciascun modello si sceglie la combinazione con la massima accuratezza
% media di validation, cioe' con il minimo errore.

nomiModelli = ["Logistica" "MLP" "CNN"];
fprintf('\n===== PARAMETRI SCELTI =====\n');
for m = nomiModelli
    righe = risultati(risultati.Modello==m,:);
    [~,migliore] = max(righe.Validation);
    disp(righe(migliore,:));
end
if provaRapida
    fprintf(['PROVA RAPIDA: valori non significativi. Se non ci sono stati ' ...
        'errori, imposta provaRapida = false.\n']);
end

%% 9. TEMPI DI CALCOLO
% Per ogni modello: numero di addestramenti, durata complessiva e durata
% media di uno. La media comprende strutture di dimensioni diverse: il tempo
% di ciascuna combinazione e' nella colonna Minuti della tabella precedente.
% I tempi dipendono dal computer, quindi si riporta anche il numero di core.

nMod = numel(nomiModelli);
addestramenti = zeros(nMod,1);
minutiAddestramento = zeros(nMod,1);
for r = 1:nMod
    diModello = [griglia.modello] == nomiModelli(r);
    addestramenti(r) = sum(diModello)*K;
    minutiAddestramento(r) = sum(minuti(diModello,:),'all');
end
secondiMedi = 60*minutiAddestramento./addestramenti;
tempi = table(nomiModelli',addestramenti,minutiAddestramento,secondiMedi, ...
    'VariableNames',{'Modello','Addestramenti','MinutiTotali','SecondiMedi'});
writetable(tempi,[nomeFile '_tempi.csv']);

fprintf('===== TEMPI DI CALCOLO =====\n');
disp(tempi);
fprintf('Solo addestramento: %.1f minuti\n',sum(minutiAddestramento));
fprintf('Totale, compresi lettura e valutazione: %.1f minuti\n',minutiTotali);
fprintf('Core CPU: %d, MATLAB %s\n',feature('numcores'),version);

%% 10. GRAFICO
% Un riquadro per modello e una linea per struttura. Le barre rappresentano
% la deviazione standard sui fold.

% Le linee sono leggermente spostate in orizzontale, per non sovrapporre le
% barre: i valori di lambda sono comunque quelli indicati sull'asse.

figure('Position',[100 100 1200 380]);
try
    theme(gcf,'light');     % sfondo chiaro, adatto alla relazione
catch
    % le versioni di MATLAB senza temi usano gia' lo sfondo chiaro
end
for r = 1:numel(nomiModelli)
    subplot(1,numel(nomiModelli),r);
    hold on;
    righe = risultati(risultati.Modello==nomiModelli(r),:);
    strutture = unique(righe(:,{'Strati','Ampiezza'}),'rows');
    for s = 1:height(strutture)
        linea = righe(righe.Strati==strutture.Strati(s) & ...
            righe.Ampiezza==strutture.Ampiezza(s),:);
        spostamento = 0.07*(s-(height(strutture)+1)/2);
        errorbar((1:height(linea))+spostamento,linea.Validation,linea.DevStd,'-o', ...
            'LineWidth',1.2,'DisplayName',sprintf('%d strati, ampiezza %d', ...
            strutture.Strati(s),strutture.Ampiezza(s)));
    end
    % valori di lambda equidistanti: lambda = 0 non esiste in scala logaritmica
    xticks(1:height(linea));
    xticklabels(string(linea.Lambda));
    xlim([0.5 height(linea)+0.5]);
    xlabel('\lambda');
    ylabel('Accuratezza di validation (%)');
    title(nomiModelli(r));
    grid on;
    if nomiModelli(r) ~= "Logistica"
        legend('Location','best');
    end
end
exportgraphics(gcf,[nomeFile '.png'],'Resolution',200);


%% FUNZIONE: COSTRUZIONE DELLA RETE

function layers = costruisciRete(g)
% Costruisce la rete descritta da g (modello, strati, ampiezza).

nClassi = 2;

switch g.modello

    case "Logistica"
        % Nessuno strato nascosto: l'uscita dipende da una combinazione
        % lineare dei pixel, trasformata in probabilita' dalla softmax. Con
        % due classi equivale alla regressione logistica.
        layers = featureInputLayer(40*24);

    case "MLP"
        % Ogni strato nascosto ha meta' dei neuroni del precedente. Con 2
        % strati e ampiezza 256 si ottiene la rete del docente: 256 e 128.
        layers = featureInputLayer(40*24);
        for s = 1:g.strati
            neuroni = g.ampiezza/2^(s-1);
            layers = [layers; fullyConnectedLayer(neuroni); reluLayer]; %#ok<AGROW>
        end

    case "CNN"
        % Ogni strato applica filtri 3x3, che riconoscono strutture locali
        % come macchie e bande. Il max pooling dimezza altezza e larghezza,
        % mentre il numero di filtri raddoppia. 'Normalization' e' 'none'
        % perche' le immagini sono gia' standardizzate.
        layers = imageInputLayer([40 24 1],'Normalization','none');
        for s = 1:g.strati
            filtri = g.ampiezza*2^(s-1);
            layers = [layers; ...
                convolution2dLayer(3,filtri,'Padding','same'); ...
                reluLayer]; %#ok<AGROW>
            if s < g.strati     % nessun pooling dopo l'ultimo strato
                layers = [layers; maxPooling2dLayer(2,'Stride',2)]; %#ok<AGROW>
            end
        end
end

% Parte finale comune: un neurone per classe, softmax per ottenere le
% probabilita' e scelta della classe piu' probabile.
layers = [layers; fullyConnectedLayer(nClassi); softmaxLayer; classificationLayer];
end
