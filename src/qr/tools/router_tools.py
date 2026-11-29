"""Read-only projections for the Router model."""


def router_tools(report):
    def router_status() -> dict:
        """Read selected investor health, pending review requests and current audit status."""
        return {
            item.definition.investor: {
                "status": item.status.model_dump(mode="json"),
                "pending": [
                    request.model_dump(mode="json")
                    for request in item.requests
                    if request.proposal is None
                ],
                "actions": [audit.model_dump(mode="json") for audit in item.actions[-5:]],
            }
            for item in report().investors
        }

    def report_summary() -> dict:
        """Read the current typed aggregate for the selected investors and research briefs."""
        return report().model_dump(mode="json")

    return [router_status, report_summary]
