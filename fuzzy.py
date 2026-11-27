import numpy as np


def calculate_centers(data, u, m):
    weights = u ** m
    centers = np.zeros((u.shape[1], data.shape[1]))

    for j in range(u.shape[1]):
        total = weights[:, j].sum()
        if total == 0:
            raise ValueError("Порожній кластер. Змініть параметри або seed.")
        weighted_data = data * weights[:, j].reshape(-1, 1)
        centers[j] = weighted_data.sum(axis=0) / total

    return centers


def calculate_distances(data, centers):
    distances = np.zeros((len(data), len(centers)))

    for j in range(len(centers)):
        distances[:, j] = np.linalg.norm(data - centers[j], axis=1)

    return distances


def update_membership(distances, m):
    u = np.zeros_like(distances)

    for i in range(len(distances)):
        zero = distances[i] == 0

        if np.any(zero):
            u[i, zero] = 1 / zero.sum()
        else:
            weights = (distances[i].min() / distances[i]) ** (2 / (m - 1))
            u[i] = weights / weights.sum()

    return u


def fuzzy_c_means(data, c=3, m=2.0, error=0.00001, max_iter=300, seed=42):
    if not 2 <= c < len(data):
        raise ValueError("Кількість кластерів має бути від 2 до n - 1.")
    if not np.isfinite(m) or m <= 1:
        raise ValueError("Параметр m має бути скінченним і більшим за 1.")
    if not np.isfinite(error) or error <= 0 or max_iter < 1:
        raise ValueError("Точність і кількість ітерацій мають бути додатними.")

    rng = np.random.default_rng(seed)
    u = rng.random((len(data), c))
    u = u / u.sum(axis=1, keepdims=True)
    centers = calculate_centers(data, u, m)
    history = []
    converged = False

    for iteration in range(1, max_iter + 1):
        distances = calculate_distances(data, centers)
        new_u = update_membership(distances, m)
        change = np.linalg.norm(new_u - u)
        u = new_u
        centers = calculate_centers(data, u, m)
        distances = calculate_distances(data, centers)
        objective = np.sum((u ** m) * (distances ** 2))
        history.append(float(objective))

        if change < error:
            converged = True
            break

    return centers, u, history, iteration, converged
