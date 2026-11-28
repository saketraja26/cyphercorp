import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowRight, Check } from "lucide-react";
import { getNextStep } from "../services/api";

/**
 * "Next best step": one concrete recommendation for the user's latest dataset, with the
 * clean -> ask -> predict journey shown as a small progress track.
 */
export default function NextStepCard({ refreshKey }) {
  const navigate = useNavigate();
  const [step, setStep] = useState(null);

  useEffect(() => {
    let cancelled = false;
    getNextStep()
      .then((data) => {
        if (!cancelled) setStep(data);
      })
      .catch(() => {
        if (!cancelled) setStep(null);
      });
    return () => {
      cancelled = true;
    };
  }, [refreshKey]);

  if (!step) return null;

  const currentKey = step.journey.find((j) => !j.done)?.key;

  return (
    <section className="next-step" aria-label="Next best step">
      <div className="next-step-main">
        <p className="eyebrow">NEXT BEST STEP</p>
        <h2>{step.title}</h2>
        <p className="next-step-detail">{step.detail}</p>
        <ol className="next-step-journey" aria-label="Your journey">
          {step.journey.map((j) => (
            <li
              key={j.key}
              className={`${j.done ? "done" : ""}${j.key === currentKey ? " current" : ""}`}
            >
              <span className="next-step-dot" aria-hidden="true">
                {j.done ? <Check size={11} strokeWidth={3} /> : null}
              </span>
              {j.label}
            </li>
          ))}
        </ol>
      </div>

      <button type="button" className="primary-button" onClick={() => navigate(step.cta_path)}>
        {step.cta_label}
        <ArrowRight size={16} />
      </button>
    </section>
  );
}
