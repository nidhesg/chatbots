import argparse
from buggy_pkg.math_utils import mean, median, factorial, slugify

def main():
    p = argparse.ArgumentParser(description="Buggy math/str utils")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_mean = sub.add_parser("mean")
    p_mean.add_argument("nums", help="comma-separated numbers")

    p_median = sub.add_parser("median")
    p_median.add_argument("nums", help="comma-separated numbers")

    p_fact = sub.add_parser("factorial")
    p_fact.add_argument("n", type=int)

    p_slug = sub.add_parser("slug")
    p_slug.add_argument("text")

    args = p.parse_args()
    if args.cmd == "mean":
        nums = [float(x) for x in args.nums.split(",") if x.strip()]
        print(mean(nums))
    elif args.cmd == "median":
        nums = [float(x) for x in args.nums.split(",") if x.strip()]
        print(median(nums))
    elif args.cmd == "factorial":
        print(factorial(args.n))
    elif args.cmd == "slug":
        print(slugify(args.text))

if __name__ == "__main__":
    main()
