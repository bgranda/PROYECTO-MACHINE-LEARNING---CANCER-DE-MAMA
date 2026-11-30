# Modelo PCA + K-Means

# Es necesario primero escalar en train, no se usa y_train

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

# Varianza por PCA

pca = PCA()

X_train_pca = pca.fit_transform(X_train_scaled)

varianza_acumulada = np.cumsum(pca.explained_variance_ratio_)

plt.figure(figsize=(8,5))

plt.plot(
    range(1, len(varianza_acumulada)+1),
    varianza_acumulada,
    marker='o'
)

plt.xlabel('Número de componentes')
plt.ylabel('Varianza acumulada')
plt.title('Varianza explicada por PCA')
plt.grid(True)

plt.show()

# Elegir nº componentes

pca = PCA(n_components=0.90)
X_train_pca = pca.fit_transform(X_train_scaled)

print("Número de componentes:", pca.n_components_)
print("Varianza explicada:", pca.explained_variance_ratio_.sum())

# Método del codo

inertia = []

for k in range(1,11):

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_train_pca)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8,5))

plt.plot(
    range(1,11),
    inertia,
    marker='o'
)

plt.xlabel('Número de clusters')
plt.ylabel('Inercia')
plt.title('Método del codo')

plt.show()

# Índice de Silhouette

for k in range(2,11):

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)

    labels = kmeans.fit_predict(X_train_pca)

    score = silhouette_score(X_train_pca, labels)

    print(f"k={k}: {score:.3f}")

# Entrenamiento K-Means

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

clusters = kmeans.fit_predict(X_train_pca)

df_clusters = X_train.copy()
df_clusters["Cluster"] = clusters
df_clusters["Survival Months"] = y_train

df_clusters["Cluster"].value_counts()

pca_2d = PCA(n_components=2, random_state=42)
X_train_pca_2d = pca_2d.fit_transform(X_train_scaled)

plt.figure(figsize=(10,7))

sns.scatterplot(
    x=X_train_pca_2d[:,0],
    y=X_train_pca_2d[:,1],
    hue=clusters,
    palette='Set2',
    alpha=0.7
)

plt.title("Clusters obtenidos mediante PCA + K-Means")
plt.xlabel("PC1")
plt.ylabel("PC2")

plt.show()