from sklearn import datasets


def generate_swissroll_data_set(nb_points, noise, random_state=None):
    """
        Generates a swiss roll dataset, with number of points `nb_points` and
        a standard deviation of gaussian noise `noise`. Pass an int as
        `random_state` to get the same dataset on every run.
    """
    return datasets.make_swiss_roll(nb_points, noise=noise, random_state=random_state)