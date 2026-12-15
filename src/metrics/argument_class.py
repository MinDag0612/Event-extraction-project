from metrics.base_metrics import BaseMetrics


class AC(BaseMetrics):
    """
    Argument Classification

    An argument is correct if:
    - argument span (or text in text mode) matches
    - event type and the full set of triggers match
    - argument role matches
    """

    bind_trigger = True

    def update(self, prediction, gold):
        pred_arguments = self._extract_arguments(prediction)
        gold_arguments = self._extract_arguments(gold)

        pred_set = set(pred_arguments)
        gold_set = set(gold_arguments)

        tp = len(pred_set & gold_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)

        self.update_counts(tp, fp, fn)

    def _extract_arguments(self, data):
        arguments = []

        for event in data.get("events", []):
            event_type = event.get("event_type")
            triggers = frozenset(self.match_key(t) for t in event["trigger"]) if self.bind_trigger else None

            for argument in event.get("arguments", []):
                role = argument.get("role")

                for mention in argument.get("mentions", []):
                    key = self.match_key(mention)

                    arguments.append((triggers, event_type, key, role))

        return arguments