# Stato del progetto

Ultimo aggiornamento: 2026-12-31

## In sintesi

Ramo `matlab-infrared`: linguaggio MATLAB e dataset InfraredSolarModules (immagini termiche di moduli fotovoltaici). Problema principale: binario, modulo sano o con anomalia. Estensione: 7 classi bilanciate. Si confrontano regressione logistica, rete multistrato e CNN. Cross validation sul binario eseguita; prossimo passo: eventuale estensione della griglia della CNN, poi valutazione sul test set. Su `main` linguaggio e dataset restano aperti, per poter tornare indietro.

## Scadenza

**15 gennaio 2027** (posticipata; quella iniziale era il 18 dicembre 2026).

## Fatto

- [x] Ambiente virtuale `.venv` (Python 3.13.0, nessun pacchetto installato)
- [x] Repository git inizializzato e collegato a `origin`
- [x] `.gitignore` con il materiale del corso escluso
- [x] `CLAUDE.md` e `STATO.md`
- [x] Linguaggio e dataset scelti: MATLAB e InfraredSolarModules
- [x] MiKTeX e LaTeX Workshop installati
- [x] Struttura della relazione creata, compilazione verificata da terminale e in VS Code
- [x] InfraredSolarModules scaricato in `Elaborato/dati/` e controllato: 20.000 immagini 24×40 in scala di grigi, nessuna illeggibile o senza etichetta; 22 copie identiche, 6 delle quali con etichette diverse (da gestire prima della suddivisione). Leggere dallo zip, senza estrarlo in OneDrive
- [x] Prova di CIFAR-10 su MATLAB Online (8 core, Deep Learning Toolbox disponibile) con `Elaborato/codice/test_cifar10.m`, 10 epoche: MLP 0,7 min, accuratezza training 51,26%, test 48,10%; CNN 3,2 min, training 79,74%, test 68,09%
- [x] Prova di InfraredSolarModules con `Elaborato/codice/test_infrared.m`, parametri non ottimizzati, accuratezza sul validation set (test set non usato). Binario: logistica 63,4%, MLP 82,1%, CNN 87,5%. 7 classi bilanciate: logistica 34,8%, MLP 54,2%, CNN 60,6% (training 86,8%: overfitting)
- [x] Primo commit e push
- [x] Cross validation sul binario (35 combinazioni, 5 fold, 10 epoche, circa 61 minuti su 8 core, MATLAB R2026b). Scelte, con accuratezza media di validation: logistica λ=0,0001 → 61,8% (±1,4); MLP 3 strati, 256 neuroni, λ=0,001 → 82,5% (±0,6); CNN 3 strati, 32 filtri, λ=0,0001 → 88,3% (±0,8), anomalie riconosciute 81,4%. Un addestramento: MLP circa 7 s, CNN circa 73 s

## Da fare

- [ ] Decidere se estendere la griglia della CNN: la combinazione migliore è al bordo (più strati, più filtri, λ minimo) e il divario training-validation è piccolo
- [ ] Scegliere i parametri dai risultati e addestrare i modelli finali
- [ ] Valutare i risultati sul test set
- [ ] Scrivere la relazione (ora contiene solo segnaposto)
- [ ] Citare nella relazione i codici del docente usati come base (vedi `Elaborato/codice/README.md`)
- [ ] Inviare la relazione al docente

## Decisioni

| Data | Decisione | Motivo |
|---|---|---|
| 2026-12-28 | Solo i file creati da ora in poi vanno in git | Tenere il materiale del corso fuori dal repository |
| 2026-12-28 | Linguaggio: Python (superata il 2026-12-30) | Preferenza personale |
| 2026-12-28 | Ambito: classificazione di immagini (dataset e modello in discussione) | Interesse personale |
| 2026-12-28 | Relazione in LaTeX, scritta in VS Code | Preferenza personale |
| 2026-12-28 | Dataset in `Elaborato/dati/`, escluso da git | Tenere tutto nel progetto; si può riscaricare |
| 2026-12-30 | Linguaggio: MATLAB | È quello usato a lezione; MATLAB Online ha il Deep Learning Toolbox |
| 2026-12-30 | Dataset: InfraredSolarModules | Applicazione concreta, binario bilanciato, addestramenti brevi, buoni risultati nella prova |
| 2026-12-30 | Lavoro sul ramo `matlab-infrared` | Poter tornare su `main` se la scelta non funziona |
