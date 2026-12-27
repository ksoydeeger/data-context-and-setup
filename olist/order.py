import pandas as pd
from datetime import timedelta
import numpy as np
from olist.utils import haversine_distance
from olist.data import Olist


class Order:
    '''
    DataFrames containing all orders as index,
    and various properties of these orders as columns
    '''
    def __init__(self):
        # Assign an attribute ".data" to all new instances of Order
        self.data = Olist().get_data()

    def get_wait_time(self, is_delivered=True):
        """
        Return order waiting times and delivery delays.
        """
        orders = self.data["orders"].copy()

        if is_delivered:
            orders = orders[orders["order_status"] == "delivered"].copy()

        orders["order_purchase_timestamp"] = pd.to_datetime(
            orders["order_purchase_timestamp"]
        )

        orders["order_delivered_customer_date"] = pd.to_datetime(
            orders["order_delivered_customer_date"]
        )

        orders["order_estimated_delivery_date"] = pd.to_datetime(
            orders["order_estimated_delivery_date"]
        )

        orders["wait_time"] = (
            orders["order_delivered_customer_date"]
            - orders["order_purchase_timestamp"]
        ) / timedelta(days=1)

        orders["expected_wait_time"] = (
            orders["order_estimated_delivery_date"]
            - orders["order_purchase_timestamp"]
        ) / timedelta(days=1)

        orders["delay_vs_expected"] = (
            orders["wait_time"] - orders["expected_wait_time"]
        ).clip(lower=0)

        return orders[[
            "order_id",
            "wait_time",
            "expected_wait_time",
            "delay_vs_expected",
            "order_status"
        ]]

    def get_review_score(self):
        """Return review scores and star indicators."""
        reviews = self.data["order_reviews"].copy()

        reviews["dim_is_five_star"] = reviews["review_score"].map(
            lambda score: 1 if score == 5 else 0
        )

        reviews["dim_is_one_star"] = reviews["review_score"].map(
            lambda score: 1 if score == 1 else 0
        )

        return reviews[[
            "order_id",
            "dim_is_five_star",
            "dim_is_one_star",
            "review_score"
        ]]

    def get_number_items(self):
        """Return the number of items per order."""
        return (
            self.data["order_items"]
            .groupby("order_id")["order_item_id"]
            .count()
            .reset_index(name="number_of_items")
        )

    def get_number_sellers(self):
        """Return the number of unique sellers per order."""
        return (
            self.data["order_items"]
            .groupby("order_id")["seller_id"]
            .nunique()
            .reset_index(name="number_of_sellers")
        )

    def get_price_and_freight(self):
        """Return total price and freight value per order."""
        return (
            self.data["order_items"]
            .groupby("order_id", as_index=False)[["price", "freight_value"]]
            .sum()
        )

    # Optional
    def get_distance_seller_customer(self):
        """
        Returns a DataFrame with:
        order_id, distance_seller_customer
        """
        pass  # YOUR CODE HERE

    def get_training_data(self,
                          is_delivered=True,
                          with_distance_seller_customer=False):
        """Return a clean DataFrame combining order features."""

        training = self.get_wait_time(is_delivered=is_delivered)

        training = training.merge(self.get_review_score(), on="order_id")
        training = training.merge(self.get_number_items(), on="order_id")
        training = training.merge(self.get_number_sellers(), on="order_id")
        training = training.merge(self.get_price_and_freight(), on="order_id")

        if with_distance_seller_customer:
            training = training.merge(
                self.get_distance_seller_customer(),
                on="order_id"
            )

        return training.dropna().reset_index(drop=True)
