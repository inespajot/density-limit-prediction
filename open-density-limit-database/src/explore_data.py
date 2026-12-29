from src.preprocessing import load_data, run_day


def main():
    """Count density limit and normal discharges for each day"""

    df = load_data()
    shots = df.groupby("discharge_ID")["density_limit_phase"].max().reset_index()
    shots["day"] = run_day(shots["discharge_ID"])
    # e.g. 1000609 is 9 June 2000, so 100 -> 2000
    shots["year"] = 1900 + shots["day"] // 10000

    is_event = shots["density_limit_phase"] == 1
    days = shots.groupby("day")["density_limit_phase"].agg(["sum", "size"])
    event_days = days[days["sum"] > 0]

    print(f"{len(shots)} discharges on {len(days)} days")
    print(f"{is_event.sum()} density-limit discharges on {len(event_days)} days\n")

    table = event_days.assign(normal=event_days["size"] - event_days["sum"])
    print(table.rename(columns={"sum": "events"})[["events", "normal"]].to_string())

    print("\nDischarges per year:")
    years = shots.groupby(["year", "density_limit_phase"]).size().unstack(fill_value=0)
    print(years.rename(columns={0: "normal", 1: "events"}).to_string())


if __name__ == "__main__":
    main()
