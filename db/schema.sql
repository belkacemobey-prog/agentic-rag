-- Schema de la base d'experiences d'apprentissage automatique
-- Mini-projet Agentic RAG - G4
-- 3 tables relationnelles avec cles etrangeres

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS experiences;
DROP TABLE IF EXISTS algorithmes;
DROP TABLE IF EXISTS datasets;

CREATE TABLE algorithmes (
    id INTEGER PRIMARY KEY,
    nom TEXT NOT NULL,
    famille TEXT NOT NULL,
    type_apprentissage TEXT NOT NULL      -- supervise / non supervise
);

CREATE TABLE datasets (
    id INTEGER PRIMARY KEY,
    nom TEXT NOT NULL,
    domaine TEXT NOT NULL,
    nb_exemples INTEGER NOT NULL,
    nb_variables INTEGER NOT NULL,
    tache TEXT NOT NULL                   -- classification / regression
);

CREATE TABLE experiences (
    id INTEGER PRIMARY KEY,
    algorithme_id INTEGER NOT NULL REFERENCES algorithmes(id),
    dataset_id INTEGER NOT NULL REFERENCES datasets(id),
    precision REAL NOT NULL,              -- exactitude sur le jeu de test (0 a 1)
    temps_entrainement_s REAL NOT NULL
);
