#!/usr/bin/env python3
"""Save a year of contribution data for the 3D city (needs GITHUB_TOKEN)."""
import json
import os
import sys
import urllib.request

USER = os.environ.get("CITY_USER", "phnxash")
QUERY = """query($u:String!,$q:String!){
  user(login:$u){contributionsCollection{contributionCalendar{
    totalContributions weeks{contributionDays{contributionCount}}}}}
  search(query:$q,type:ISSUE){issueCount}}"""


def main():
    variables = {"u": USER, "q": f"is:pr is:merged is:public author:{USER} -user:{USER}"}
    request = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": QUERY, "variables": variables}).encode(),
        headers={"Authorization": "bearer " + os.environ["GITHUB_TOKEN"]},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        reply = json.load(response)
    if reply.get("errors"):
        sys.exit(f"GitHub API error: {reply['errors']}")
    calendar = reply["data"]["user"]["contributionsCollection"]["contributionCalendar"]
    data = {
        "weeks": [[d["contributionCount"] for d in w["contributionDays"]] for w in calendar["weeks"]],
        "total": calendar["totalContributions"],
        "merged": reply["data"]["search"]["issueCount"],
    }
    with open(sys.argv[1], "w", encoding="utf-8") as handle:
        json.dump(data, handle, separators=(",", ":"))


if __name__ == "__main__":
    main()
