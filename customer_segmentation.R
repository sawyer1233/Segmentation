# -------------------------------
# SIEĆ NIENADZOROWANA
# -------------------------------

library(tidyverse)

# Wczytanie danych o klientach galerii handlowej
mallcustomers <- read.csv("http://jolej.linuxpl.info/mallcustomers.csv")

# Konwersja kolumny 'Income' ze stringa na liczbę całkowitą
mallcustomers <- mallcustomers %>%
  mutate(Income = str_remove_all(Income, ",| USD"),
         Income = as.integer(Income)) 
glimpse(mallcustomers)

# Skalowanie zmiennych wejściowych (Income, SpendingScore)
mallcustomers_subset <- scale(mallcustomers[, c("Income", "SpendingScore")])

# Tworzenie siatki neuronów SOM
som_grid <- somgrid(xdim = 10, ydim = 10, topo = "hexagonal")

# Trening nienadzorowanego modelu SOM
som_model <- som(mallcustomers_subset, grid = som_grid, rlen = 200, alpha = c(0.05, 0.01))

# Wizualizacje modelu SOM
plot(som_model, type = "changes")
plot(som_model, type = "count")
plot(som_model, type = "mapping")
plot(som_model, type = "dist.neighbours")
plot(som_model, type = "codes")

# Klasteryzacja neuronów SOM metodą hierarchiczną
groups <- 7
hc_clusters <- cutree(hclust(dist(som_model$codes[[1]])), groups)

# Wizualizacja klastrów na mapie kodów SOM
plot(som_model, type = "codes", bgcol = rainbow(groups)[hc_clusters])
add.cluster.boundaries(som_model, hc_clusters)


# -------------------------------
# SIEĆ NADZOROWANA
# -------------------------------

library(kohonen)

# Wczytanie danych ponownie
mallcustomers <- read.csv("http://jolej.linuxpl.info/mallcustomers.csv")

# Czyszczenie danych - konwersja dochodu
mallcustomers <- mallcustomers %>%
  mutate(Income = str_remove_all(Income, ",| USD"),
         Income = as.integer(Income)) 
glimpse(mallcustomers)

# Konwersja płci na typ factor
mallcustomers$Gender <- as.factor(mallcustomers$Gender)

# Przygotowanie danych do modelu
mallcustomers_input <- scale(mallcustomers[, c("Income", "SpendingScore")])
mallcustomers_target <- mallcustomers$Gender

# Tworzenie siatki neuronów
grid <- somgrid(xdim = 10, ydim = 10, topo = "hexagonal")

# Trening nadzorowanego modelu SOM (xyf)
som_model <- xyf(mallcustomers_input, mallcustomers_target, grid = grid, rlen = 100, alpha = c(0.05, 0.01))
summary(som_model)

# Klasteryzacja neuronów SOM
groups <- 7
hc <- cutree(hclust(dist(som_model$codes[[1]])), groups)

# Wizualizacja klastrów
plot(som_model, type = "codes", bgcol = rainbow(groups)[hc])
add.cluster.boundaries(som_model, hc)

# Predykcja etykiet klas
pred <- predict(som_model)
table(mallcustomers_target, factor(pred$predictions[[2]]))

# Przygotowanie danych jako lista: cechy + klasy
mallcustomers_list <- list(mallcustomers_input, class = mallcustomers_target)

# Trening modelu supersom
som_model2 <- supersom(mallcustomers_list, grid = grid, rlen = 200, alpha = c(0.05, 0.01))
summary(som_model2)

# Klasteryzacja neuronów
hc2 <- cutree(hclust(dist(som_model2$codes[[1]])), groups)

# Wizualizacja klastrów
plot(som_model2, type = "codes", bgcol = rainbow(groups)[hc2])
add.cluster.boundaries(som_model2, hc2)

# Predykcja klas
pred2 <- predict(som_model2)
table(mallcustomers_target, factor(pred2$predictions[[2]]))


# -------------------------------
# przejście z modelu nienadzorowanego na nadzorowany 
# -------------------------------

library(kohonen)

# Wczytanie danych
mallcustomers <- read.csv("http://jolej.linuxpl.info/mallcustomers.csv")

# Konwersja dochodu i oceny wydatków na wartości liczbowe
mallcustomers <- mallcustomers %>%
  mutate(Income = str_remove_all(Income, ",| USD"),
         Income = as.integer(Income))
glimpse(mallcustomers)
mallcustomers$SpendingScore <- as.numeric(mallcustomers$SpendingScore)

# Podział danych na zbiór treningowy i testowy
set.seed(1)
idx <- sample(1:nrow(mallcustomers), 0.3 * nrow(mallcustomers))
train <- mallcustomers[idx, ]
row.names(train) <- NULL
test <- mallcustomers[-idx, ]
row.names(test) <- NULL

# Skalowanie danych treningowych i testowych
train_input <- scale(train[, c("Income", "SpendingScore")])
test_input <- scale(test[, c("Income", "SpendingScore")])

# Trening nienadzorowanego SOM na zbiorze treningowym
som_grid <- somgrid(xdim = 5, ydim = 5, topo = "hexagonal")
som_model <- som(train_input, grid = som_grid, rlen = 200, alpha = c(0.05, 0.01), keep.data = TRUE)

# Klasteryzacja neuronów SOM
set_clusters <- 7
som_hc <- cutree(hclust(dist(som_model$codes[[1]])), set_clusters)
train_cluster <- as.factor(som_hc[som_model$unit.classif])

# Trening nadzorowanego modelu SOM
train.l.sc <- list(x = train_input, y = train_cluster)
mygrid = somgrid(5, 5, "hexagonal")
som_supervised <- supersom(train.l.sc, grid = mygrid, maxNA.fraction = 0.5)

# Predykcja dla zbioru testowego
test.l.sc <- list(x = test_input)
test_pred <- predict(som_supervised, newdata = test.l.sc)

# Połączenie danych z etykietami klastrów
train_final <- cbind(train, Cluster = train_cluster)
test_final <- cbind(test, Cluster = test_pred$predictions$y)

# Podsumowanie statystyk dla klastrów
by(train_final, train_final$Cluster, summary)
by(test_final, test_final$Cluster, summary)
