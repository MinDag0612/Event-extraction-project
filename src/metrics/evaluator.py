from metrics.trigger_ident import TI
from metrics.trigger_class import TC
from metrics.argument_ident import AI
from metrics.argument_class import AC

import json


def parse_prediction(text, *, by_text=False):
    try:
        data = text if by_text and isinstance(text, dict) else json.loads(text)

        if not isinstance(data, dict):
            return {"events": []}

        events = data.get("events")
        if not isinstance(events, list):
            return {"events": []}

        for event in events:
            if not isinstance(event, dict):
                return {"events": []}

            if not isinstance(event.get("event_type"), str):
                return {"events": []}

            triggers = event.get("trigger")
            if not isinstance(triggers, list) or not triggers:
                return {"events": []}

            for trigger in triggers:
                if not isinstance(trigger, dict):
                    return {"events": []}

                if not isinstance(trigger.get("text"), str):
                    return {"events": []}

                span = trigger.get("span")
                if not by_text and (
                    not isinstance(span, list)
                    or len(span) != 2
                    or not all(type(x) is int for x in span)
                ):
                    return {"events": []}

            arguments = event.get("arguments")
            if not isinstance(arguments, list):
                return {"events": []}

            for argument in arguments:
                if not isinstance(argument, dict):
                    return {"events": []}

                if not isinstance(argument.get("role"), str):
                    return {"events": []}

                mentions = argument.get("mentions")
                if not isinstance(mentions, list):
                    return {"events": []}

                for mention in mentions:
                    if not isinstance(mention, dict):
                        return {"events": []}

                    if not isinstance(mention.get("text"), str):
                        return {"events": []}

                    span = mention.get("span")
                    if not by_text and (
                        not isinstance(span, list)
                        or len(span) != 2
                        or not all(type(x) is int for x in span)
                    ):
                        return {"events": []}

        return data

    except (json.JSONDecodeError, TypeError):
        return {"events": []}


def _parse_eae_arguments(sample, allow_invalid=False, *, by_text=False):
    def invalid(message):
        if allow_invalid:
            return None
        raise ValueError(message)

    if isinstance(sample, str):
        try:
            sample = json.loads(sample)
        except json.JSONDecodeError:
            return invalid("EAE sample is not valid JSON")

    if not isinstance(sample, dict):
        return invalid("EAE sample must be a JSON object")

    arguments = sample.get("arguments")
    if not isinstance(arguments, list):
        return invalid("EAE sample must contain an 'arguments' list")

    argument_spans = set()
    argument_roles = set()
    for argument in arguments:
        if not isinstance(argument, dict):
            return invalid("Each argument must be a JSON object")

        role = argument.get("role")
        mentions = argument.get("mentions")
        if not isinstance(role, str) or not isinstance(mentions, list):
            return invalid("Each argument must contain a role and mentions list")

        for mention in mentions:
            if not isinstance(mention, dict):
                return invalid("Each argument mention must be a JSON object")

            if not isinstance(mention.get("text"), str):
                return invalid("Each argument mention must contain string text")

            span = mention.get("span")
            if not by_text and (
                not isinstance(span, list)
                or len(span) != 2
                or not all(type(position) is int for position in span)
            ):
                return invalid("Each argument mention must contain a two-integer span")

            key = mention["text"] if by_text else tuple(span)
            argument_spans.add(key)
            argument_roles.add((key, role))

    return argument_spans, argument_roles


def _parse_ed_triggers(sample, allow_invalid=False, *, by_text=False):
    def invalid(message):
        if allow_invalid:
            return None
        raise ValueError(message)

    if isinstance(sample, str):
        try:
            sample = json.loads(sample)
        except json.JSONDecodeError:
            return invalid("ED sample is not valid JSON")

    if not isinstance(sample, dict):
        return invalid("ED sample must be a JSON object")

    events = sample.get("events")
    if not isinstance(events, list):
        return invalid("ED sample must contain an 'events' list")

    trigger_spans = set()
    trigger_types = set()
    for event in events:
        if not isinstance(event, dict):
            return invalid("Each ED event must be a JSON object")

        event_type = event.get("event_type")
        triggers = event.get("trigger")
        if (
            not isinstance(event_type, str)
            or not isinstance(triggers, list)
            or not triggers
        ):
            return invalid("Each ED event must contain an event_type and trigger list")

        for trigger in triggers:
            if not isinstance(trigger, dict):
                return invalid("Each ED trigger must be a JSON object")

            if not isinstance(trigger.get("text"), str):
                return invalid("Each ED trigger must contain string text")

            span = trigger.get("span")
            if not by_text and (
                not isinstance(span, list)
                or len(span) != 2
                or not all(type(position) is int for position in span)
            ):
                return invalid("Each ED trigger must contain a two-integer span")

            key = trigger["text"] if by_text else tuple(span)
            trigger_spans.add(key)
            trigger_types.add((key, event_type))

    return trigger_spans, trigger_types


def _compute_prf1(true_positives, false_positives, false_negatives):
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


class Evaluator:
    by_text = False

    def __init__(self):
        self.ti = TI(by_text=self.by_text)
        self.tc = TC(by_text=self.by_text)
        self.ai = AI(by_text=self.by_text)
        self.ac = AC(by_text=self.by_text)

    def evaluate_on_sample(self, prediction, gold):
        self.ti.update(prediction, gold)
        self.tc.update(prediction, gold)
        self.ai.update(prediction, gold)
        self.ac.update(prediction, gold)

        return {
            "TI": self.ti.compute(),
            "TC": self.tc.compute(),
            "AI": self.ai.compute(),
            "AC": self.ac.compute(),
        }
        
    def evaluate_on_file(self, path):
        pass
    


    def evaluate_on_all_sample(self, predictions, golds):
        if len(predictions) != len(golds):
            raise ValueError(
                "predictions and golds must have the same length"
            )

        self.__init__()

        for prediction, gold in zip(predictions, golds):
            prediction = parse_prediction(prediction, by_text=self.by_text)

            self.ti.update(prediction, gold)
            self.tc.update(prediction, gold)
            self.ai.update(prediction, gold)
            self.ac.update(prediction, gold)

        results = {
            "TI": self.ti.compute(),
            "TC": self.tc.compute(),
            "AI": self.ai.compute(),
            "AC": self.ac.compute(),
        }

        results["avg_f1"] = sum(
            results[name]["f1"]
            for name in ("TI", "TC", "AI", "AC")
        ) / 4

        return results

    def evaluate_ed_on_all_sample(self, predictions, golds):
        """Score event detection using triggers and event types."""
        if len(predictions) != len(golds):
            raise ValueError(
                "predictions and golds must have the same length"
            )

        predicted_spans = set()
        gold_spans = set()
        predicted_types = set()
        gold_types = set()
        valid_predictions = 0

        for sample_index, (prediction, gold) in enumerate(zip(predictions, golds)):
            sample_gold_spans, sample_gold_types = _parse_ed_triggers(gold, by_text=self.by_text)
            gold_spans.update(
                (sample_index, span) for span in sample_gold_spans
            )
            gold_types.update(
                (sample_index, span, event_type)
                for span, event_type in sample_gold_types
            )

            prediction_sets = _parse_ed_triggers(
                prediction,
                allow_invalid=True,
                by_text=self.by_text,
            )
            if prediction_sets is None:
                continue

            valid_predictions += 1
            sample_predicted_spans, sample_predicted_types = prediction_sets
            predicted_spans.update(
                (sample_index, span) for span in sample_predicted_spans
            )
            predicted_types.update(
                (sample_index, span, event_type)
                for span, event_type in sample_predicted_types
            )

        return {
            "ED_TI": _compute_prf1(
                len(predicted_spans & gold_spans),
                len(predicted_spans - gold_spans),
                len(gold_spans - predicted_spans),
            ),
            "ED_TC": _compute_prf1(
                len(predicted_types & gold_types),
                len(predicted_types - gold_types),
                len(gold_types - predicted_types),
            ),
            "valid_json_rate": (
                valid_predictions / len(predictions) if predictions else 0.0
            ),
        }

    def evaluate_eae_on_all_sample(self, predictions, golds):
        if len(predictions) != len(golds):
            raise ValueError(
                "predictions and golds must have the same length"
            )

        predicted_spans = set()
        gold_spans = set()
        predicted_roles = set()
        gold_roles = set()
        valid_predictions = 0

        for sample_index, (prediction, gold) in enumerate(zip(predictions, golds)):
            gold_sets = _parse_eae_arguments(gold, by_text=self.by_text)
            sample_gold_spans, sample_gold_roles = gold_sets
            gold_spans.update((sample_index, span) for span in sample_gold_spans)
            gold_roles.update(
                (sample_index, span, role) for span, role in sample_gold_roles
            )

            prediction_sets = _parse_eae_arguments(
                prediction,
                allow_invalid=True,
                by_text=self.by_text,
            )
            if prediction_sets is None:
                continue

            valid_predictions += 1
            sample_predicted_spans, sample_predicted_roles = prediction_sets
            predicted_spans.update(
                (sample_index, span) for span in sample_predicted_spans
            )
            predicted_roles.update(
                (sample_index, span, role)
                for span, role in sample_predicted_roles
            )

        return {
            "EAE_AI": _compute_prf1(
                len(predicted_spans & gold_spans),
                len(predicted_spans - gold_spans),
                len(gold_spans - predicted_spans),
            ),
            "EAE_AC": _compute_prf1(
                len(predicted_roles & gold_roles),
                len(predicted_roles - gold_roles),
                len(gold_roles - predicted_roles),
            ),
            "valid_json_rate": (
                valid_predictions / len(predictions) if predictions else 0.0
            ),
        }


class TextBasedEvaluator(Evaluator):
    """Match exact trigger and mention text, ignoring spans for EE, ED and EAE.

    Case and whitespace matter. Identical keys within a sample count once.
    """

    by_text = True


class EarlyStoppingEvaluator(Evaluator):
    """Reproduce training Avg F1 using spans and event type, without trigger binding."""

    def __init__(self):
        super().__init__()
        self.ai.bind_trigger = self.ac.bind_trigger = False
