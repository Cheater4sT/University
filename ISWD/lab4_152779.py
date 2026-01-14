# Kirill Rodin 152779

import numpy as np
import pandas as pd

df = pd.read_csv('ratings_subset.csv')
pandas_matrix = df.pivot_table(index='userId', columns='movieId', values='rating')
matrix = df.pivot_table(index='userId', columns='movieId', values='rating').to_numpy()

# rating_film = np.array([[5,3,np.nan,np.nan],[4,3,5,2],[5,2,4,1],[5, np.nan, np.nan, 2]], dtype='float32')

def normalization(a,b):
    mask = ~np.isnan(a) & ~np.isnan(b)

    a = a[mask]
    b = b[mask]

    return(a , b)

def cosine_similarity_nan(a, b):
    a, b = normalization(a, b)
    if len(a) == 0 and len(b) == 0:
        return np.nan
    elif np.sum(a) == 0 or np.sum(b) == 0:
        return 0
    sim = (np.sum(a*b))/((np.sum(a**2)**0.5)*(np.sum(b**2)**0.5))
    return sim

def top_similarities(array, user_index, k, film_index=None):
    sim_arr = []
    indices = []

    for neighb_ind in range(len(array)):
        if neighb_ind == user_index:
            continue
        elif film_index is not None:
            if np.isnan(array[neighb_ind][film_index]):
                continue
        sim_arr.append(cosine_similarity_nan(array[user_index], array[neighb_ind]))
        indices.append(neighb_ind)

    sim_arr = np.array(sim_arr)
    indices = np.array(indices)

    neighb_arr = np.argsort(sim_arr)[::-1][:k]

    return indices[neighb_arr], sim_arr[neighb_arr]

def UBCF(matrix, user_index, k=2):
    array = matrix.copy()

    no_rating_indicies = np.asarray(np.isnan(array[user_index])).nonzero()
    for film_index in no_rating_indicies[0]:
        rating_arr = []
        neighb_arr, sim_arr = top_similarities(array, user_index, k, film_index)
        for neighb_ind in neighb_arr:
            rating_arr.append(array[neighb_ind][film_index])
        array[user_index][film_index] = round(np.sum(sim_arr*rating_arr)/np.sum(np.abs(sim_arr)),2)

    return array, no_rating_indicies

def IBCF(matrix, user_index, k=2):
    array = matrix.copy()
    no_rating_indicies = np.asarray(np.isnan(array[user_index])).nonzero()

    for non_rated_ind in no_rating_indicies[0]:
        neighb_arr, sim_arr = top_similarities(array.T, non_rated_ind, k, film_index=user_index)
        rating_arr = []

        for neighb_ind in neighb_arr:
            rating_arr.append(array[user_index][neighb_ind])

        array[user_index][non_rated_ind] = round(np.sum(sim_arr*rating_arr)/np.sum(sim_arr),1)

    return array, no_rating_indicies

ubcf_matrix, no_rating_indicies = UBCF(matrix, 0,5)
ibcf_matrix, _ = IBCF(matrix, 0, 5)

def sort_n_films(matrix, indicies, user_id, n):
    sorted = np.argsort(matrix)[::-1]
    top_n_ids = indicies[sorted[:n]]
    top_n_rating = matrix[sorted[:n]]

    print(f"Top {n} films for user {user_id}")
    for film_id, rating in zip(top_n_ids, top_n_rating):
        print(f"Film ID: {pandas_matrix.columns[film_id]}, expected rating: {rating}")

print("UBCF")
sort_n_films(ubcf_matrix[0][no_rating_indicies], no_rating_indicies[0], 0, 5)

print("\nIBCF")
sort_n_films(ibcf_matrix[0][no_rating_indicies], no_rating_indicies[0], 0, 5)


