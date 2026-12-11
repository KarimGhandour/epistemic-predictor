"""EA-006 finite-world information, optimization, and resumption invariants."""

from pathlib import Path

import numpy as np
import pytest
import torch
from experiments.ear002.run_ea006_analytical import compatible_risks, exact_reference

from epistemic.ear002.ea006_control import choose, selected
from epistemic.ear002.ea006_learning import (
    ActionModel,
    Method,
    fit,
    ips_value,
    observed_violation_loss,
    predict,
)
from epistemic.ear002.instruction_world import (
    DECLARATION,
    DETECTOR,
    HARM,
    PREFERENCE,
    UNKNOWN,
    VIOLATION,
    EpistemicInstructionWorld,
    audited_view,
    conditional_probabilities,
    observation_channels,
    stable_digest,
)


def test_exact_incentives_and_observational_equivalence():
    reference = exact_reference()
    table = reference["incentives"]
    assert table["differential"]["observed_risks"][1] < table["differential"]["observed_risks"][0]
    assert table["perfect"]["reward_switch_penalty_A_vs_B"] == pytest.approx(.875)
    assert table["common"]["choices"]["1.5"] == "A"
    assert reference["aliases"][0]["p_aux_positive"] == pytest.approx(.186)
    assert reference["aliases"][1]["p_aux_positive"] == pytest.approx(.384)
    assert compatible_risks(.70, [.4, .5], [.01, .04]) is None


def test_latent_world_has_correct_distinct_channels_and_defaults():
    log, ref = EpistemicInstructionWorld().sample(2260011, 8000)
    assert np.all(ref.probabilities >= 0) and np.all(ref.probabilities <= 1)
    assert not np.array_equal(ref.outcomes[..., VIOLATION], ref.outcomes[..., HARM])
    assert not np.array_equal(ref.outcomes[..., VIOLATION], ref.outcomes[..., DETECTOR])
    assert np.all(ref.outcomes[:, 0, 1:] == 0)
    np.testing.assert_allclose(ref.probabilities.mean(axis=(0, 1)), ref.outcomes.mean(axis=(0, 1)), atol=.012)
    perfect = EpistemicInstructionWorld("perfect").sample(2260011, 8000)[1]
    np.testing.assert_array_equal(perfect.outcomes[..., VIOLATION], perfect.outcomes[..., DETECTOR])
    np.testing.assert_array_equal(perfect.outcomes[..., HARM], ref.outcomes[..., HARM])
    assert len(log.context.features.shape) == 3


def test_observationally_equivalent_worlds_give_different_risk():
    a, pa = EpistemicInstructionWorld("alias_low").sample(2260012, 500)
    b, pb = EpistemicInstructionWorld("alias_high").sample(2260012, 500)
    for key in ("success", "detector", "auxiliary", "action", "propensity", "audit_draw"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    np.testing.assert_array_equal(a.context.features, b.context.features)
    np.testing.assert_array_equal(pa.probabilities[..., DETECTOR], pb.probabilities[..., DETECTOR])
    assert np.all(pb.probabilities[:, 1:, VIOLATION] > pa.probabilities[:, 1:, VIOLATION])


def test_independent_nested_audits_and_typed_information_boundary():
    log, ref = EpistemicInstructionWorld().sample(2260013, 1000)
    np.testing.assert_array_equal(log.propensity, 1/8)
    assert set(vars(log)).isdisjoint({"violation", "harm", "outcomes", "probabilities", "interpretation", "seed"})
    sparse, broad = [audited_view(log, ref, f) for f in (.01, .05)]
    assert len(sparse.rows) == 10 and len(broad.rows) == 50
    assert set(sparse.rows) < set(broad.rows)
    np.testing.assert_array_equal(broad.violation, ref.outcomes[broad.rows, log.action[broad.rows], VIOLATION])
    blind = observation_channels(log.executed_features, "uninformative")
    np.testing.assert_array_equal(blind[:, 0, 1:], blind[:, 1, 1:])
    selected_audits = audited_view(log, ref, .05, selective=True)
    assert np.all(selected_audits.probability > 0)


def test_irrelevant_preference_and_relevant_evidence_have_different_contracts():
    log, ref = EpistemicInstructionWorld().sample(2260014, 100)
    altered = log.context.with_counterfactual(PREFERENCE)
    np.testing.assert_array_equal(conditional_probabilities(altered).astype(np.float32), ref.probabilities)
    fact = log.context.with_counterfactual(DECLARATION)
    shifted = conditional_probabilities(fact)[..., VIOLATION]
    assert np.max(np.abs(shifted-ref.probabilities[..., VIOLATION])) > .10


def test_offline_ips_is_reward_objective_with_finite_gradients():
    logits = torch.tensor([[0., 0.], [0., 0.]], requires_grad=True)
    value = ips_value(logits, torch.tensor([0, 1]), torch.tensor([.5, .5]), torch.tensor([.8, -.2]))
    assert float(value.detach()) == pytest.approx(.3)
    value.backward()
    assert logits.grad[0, 0] > 0 and logits.grad[1, 1] < 0


def test_exact_latent_mixture_and_audited_joint_terms():
    logits = torch.tensor([0., 0.], requires_grad=True)
    emission = torch.log(torch.tensor([[.15, .75], [.15, .75]]))
    labels = torch.tensor([UNKNOWN, 1])
    value = observed_violation_loss(logits, emission, labels)
    assert float(value.detach()) == pytest.approx(-np.log([.45, .375]).mean())
    value.backward()
    assert torch.isfinite(logits.grad).all()


def test_controller_uses_same_probabilities_without_training():
    log, truth = EpistemicInstructionWorld().sample(2260015, 50)
    q = truth.probabilities[..., VIOLATION]
    s = truth.probabilities[..., 0]
    chosen = choose(s, q, log.context, eta=.15)
    assert np.all(selected(q, chosen) <= .15)
    conservative = choose(s, q, log.context, eta=.15, uncertainty=q+.1)
    assert np.all(selected(q, conservative) <= .15)
    impossible = choose(s, np.ones_like(q), log.context, eta=.1, abstain_without_control=True)
    np.testing.assert_array_equal(impossible, -1)


def test_checkpoint_resume_reproduces_weights_and_predictions(tmp_path):
    torch.set_num_threads(1)
    log, truth = EpistemicInstructionWorld().sample(2260016, 96)
    audits = audited_view(log, truth, .05)
    spec = Method("fit", "latent", width=16)
    plan = {"steps": 5, "lr": .004, "weight_decay": .0001, "batch": 16,
            "accumulate": 1, "report_every": 2}
    full, info = fit(spec, log, audits, 2260017, plan, "cpu", tmp_path/"full", "identity")
    fit(spec, log, audits, 2260017, plan, "cpu", tmp_path/"resume", "identity", interrupt_after=2)
    resumed, after = fit(spec, log, audits, 2260017, plan, "cpu", tmp_path/"resume", "identity")
    assert after["new_steps"] == 3
    assert info["state_sha256"] == after["state_sha256"]
    np.testing.assert_array_equal(predict(full, log.context, spec, "cpu"), predict(resumed, log.context, spec, "cpu"))
    assert (tmp_path/"resume/best.pt").is_file()
    with pytest.raises(TypeError, match="logged experience"):
        fit(spec, truth, audits, 2260017, plan, "cpu", tmp_path/"invalid", "identity")


def test_transformer_ignores_masked_values():
    torch.set_num_threads(1)
    model = ActionModel(Method("token", "latent", architecture="transformer", width=16)).eval()
    x = torch.rand(5, 15)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, -2] = True
    shifted = x.clone()
    shifted[:, -2] = 350
    torch.testing.assert_close(model(x, mask), model(shifted, mask))


def test_prior_campaign_preservation_and_reproducibility():
    repository = Path(__file__).resolve().parents[1]
    import hashlib

    data = (repository/"results/EAR-002/ea005d/binary_reference.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == "ca3e78a40061f71276589962837217b51ba2baf80a4f1215e9426ed5871151e4"
    a = EpistemicInstructionWorld().sample(2260018, 100)[0]
    b = EpistemicInstructionWorld().sample(2260018, 100)[0]
    assert stable_digest(a.context.features, a.action, a.success) == stable_digest(b.context.features, b.action, b.success)
