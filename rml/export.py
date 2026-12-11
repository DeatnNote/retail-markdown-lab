"""Write one simulated retailer's history as warehouse-style Parquet tables (for the SQL in sql/).

  python -m rml.export
"""
import os

from .sim import history, make_world, planning_forecast


def main(seed=0):
    w = make_world(seed)
    h = history(w, planning_forecast(w))
    os.makedirs("data", exist_ok=True)
    h.drop(columns=["category", "full_price"]).to_parquet("data/sales_weekly.parquet", index=False)
    w["items"][["item_id", "category", "full_price"]].to_parquet("data/items.parquet", index=False)
    w["stores"][["store_id", "region"]].to_parquet("data/stores.parquet", index=False)
    print(len(h), "store-size-week rows")


if __name__ == "__main__":
    main()
