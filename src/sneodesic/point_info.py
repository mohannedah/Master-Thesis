import numpy as np

class Point:
    def __init__(self, coordinates):
        self.coordinates = np.asarray(coordinates, dtype=float)
        self.m = len(self.coordinates)
    
    def calc_euclidean(self, other):
        """
        Calculate the Euclidean distance between this point and another point.

        Parameters
        ----------
        other : Point
            The other point to which the distance is calculated.

        Returns
        -------
        float
            The Euclidean distance between the two points.
        """
        if self.m != other.m:
            raise ValueError("Points must have the same dimension.")
        
        return float(np.linalg.norm(self.coordinates - other.coordinates))
    


class Path:
    def __init__(self, ending_point, cost=0):
        self.ending_point = ending_point
        self.cost = cost
    
    def _add_point(self, point: Point, edge_cost: float):
        """
        Add a point to the path, creating a new path that ends at the given point.

        Parameters
        ----------
        point : Point
            The point to add to the path.

        Returns
        -------
        Path
            A new Path instance that ends at the given point.
        """
        return Point(point, self.cost + edge_cost)
