-- Alimentation de la base db/ml.db
-- Valeurs ILLUSTRATIVES, creees pour le mini-projet (pas des experiences reelles)

PRAGMA foreign_keys = ON;

DELETE FROM experiences;
DELETE FROM algorithmes;
DELETE FROM datasets;

INSERT INTO algorithmes (id, nom, famille, type_apprentissage) VALUES
    (1, 'kNN', 'Voisins', 'supervise'),
    (2, 'SVM', 'Noyaux', 'supervise'),
    (3, 'Arbre de decision', 'Arbres', 'supervise'),
    (4, 'Foret aleatoire', 'Arbres', 'supervise'),
    (5, 'Reseau de neurones', 'Reseaux de neurones', 'supervise'),
    (6, 'K-means', 'Partitionnement', 'non supervise');

INSERT INTO datasets (id, nom, domaine, nb_exemples, nb_variables, tache) VALUES
    (1, 'Iris', 'botanique', 150, 4, 'classification'),
    (2, 'Wine', 'chimie', 178, 13, 'classification'),
    (3, 'Breast Cancer Wisconsin', 'sante', 569, 30, 'classification'),
    (4, 'Titanic', 'histoire', 891, 11, 'classification'),
    (5, 'MNIST', 'vision', 70000, 784, 'classification');

-- experiences : (algorithme_id, dataset_id, precision, temps_entrainement_s)
INSERT INTO experiences (algorithme_id, dataset_id, precision, temps_entrainement_s) VALUES
    (1, 1, 0.96, 0.01), (2, 1, 0.97, 0.02), (3, 1, 0.94, 0.01), (4, 1, 0.96, 0.15), (5, 1, 0.97, 1.2),
    (1, 2, 0.95, 0.01), (2, 2, 0.98, 0.02), (3, 2, 0.91, 0.01), (4, 2, 0.98, 0.18), (5, 2, 0.97, 1.5),
    (1, 3, 0.96, 0.02), (2, 3, 0.97, 0.05), (3, 3, 0.93, 0.02), (4, 3, 0.96, 0.25), (5, 3, 0.97, 2.0),
    (1, 4, 0.78, 0.02), (2, 4, 0.81, 0.10), (3, 4, 0.80, 0.02), (4, 4, 0.83, 0.30), (5, 4, 0.82, 3.0),
    (1, 5, 0.97, 25.0), (2, 5, 0.98, 420.0), (3, 5, 0.88, 12.0), (4, 5, 0.97, 95.0), (5, 5, 0.99, 600.0);
