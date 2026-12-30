# Stato del progetto

Ultimo aggiornamento: 2026-12-30

## In sintesi

Ambiente, repository e struttura della relazione pronti. Dataset e modello da confermare: la proposta è InfraredSolarModules (immagini termiche di moduli fotovoltaici), prima come problema binario anomalia sì/no e poi, se resta tempo, a 12 classi; confronto tra regressione logistica, rete multistrato e CNN, in Python con PyTorch.

## Scadenza

**15 gennaio 2027** (posticipata; quella iniziale era il 18 dicembre 2026).

## Fatto

- [x] Ambiente virtuale `.venv` (Python 3.13.0, nessun pacchetto installato)
- [x] Repository git inizializzato e collegato a `origin`
- [x] `.gitignore` con il materiale del corso escluso
- [x] `CLAUDE.md` e `STATO.md`
- [x] Linguaggio scelto: Python
- [x] MiKTeX e LaTeX Workshop installati
- [x] Struttura della relazione creata, compilazione verificata da terminale e in VS Code
- [x] InfraredSolarModules scaricato in `Elaborato/dati/` e controllato: 20.000 immagini 24×40 in scala di grigi, nessuna illeggibile o senza etichetta; 22 copie identiche, 6 delle quali con etichette diverse (da gestire prima della suddivisione). Leggere dallo zip, senza estrarlo in OneDrive
- [x] Prova di CIFAR-10 su MATLAB Online (8 core, Deep Learning Toolbox disponibile) con `Elaborato/codice/test_cifar10.m`, 10 epoche: MLP 0,7 min, accuratezza training 51,26%, test 48,10%; CNN 3,2 min, training 79,74%, test 68,09%
- [x] Prova di InfraredSolarModules con `Elaborato/codice/test_infrared.m`, parametri non ottimizzati, accuratezza sul validation set (test set non usato). Binario: logistica 63,4%, MLP 82,1%, CNN 87,5%. 7 classi bilanciate: logistica 34,8%, MLP 54,2%, CNN 60,6% (training 86,8%: overfitting)
- [x] Primo commit e push

## Da fare

- [ ] Decidere dataset e linguaggio (proposta: InfraredSolarModules in MATLAB)
- [ ] Scegliere il dataset
- [ ] Scegliere il modello
- [ ] Scegliere le librerie e installare i pacchetti
- [ ] Preparare i dati e separare il test set
- [ ] Addestrare il modello e scegliere i parametri con la cross validation
- [ ] Valutare i risultati sul test set
- [ ] Scrivere la relazione (ora contiene solo segnaposto)
- [ ] Citare nella relazione i codici del docente usati come base (vedi `Elaborato/codice/README.md`)
- [ ] Inviare la relazione al docente

## Decisioni

| Data | Decisione | Motivo |
|---|---|---|
| 2026-12-28 | Solo i file creati da ora in poi vanno in git | Tenere il materiale del corso fuori dal repository |
| 2026-12-28 | Linguaggio: Python | Preferenza personale |
| 2026-12-28 | Ambito: classificazione di immagini (dataset e modello in discussione) | Interesse personale |
| 2026-12-28 | Relazione in LaTeX, scritta in VS Code | Preferenza personale |
| 2026-12-28 | Dataset in `Elaborato/dati/`, escluso da git | Tenere tutto nel progetto; si può riscaricare |
