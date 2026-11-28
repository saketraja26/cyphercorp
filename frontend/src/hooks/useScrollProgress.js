import { useEffect, useState } from "react";

const clamp01 = (n) => Math.min(1, Math.max(0, n));

/** True when the user asks the OS/browser for reduced motion. Updates live. */
export function useReducedMotion() {
  const query = "(prefers-reduced-motion: reduce)";
  const [reduced, setReduced] = useState(
    () => typeof window !== "undefined" && window.matchMedia(query).matches
  );

  useEffect(() => {
    const mq = window.matchMedia(query);
    const onChange = () => setReduced(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  return reduced;
}

/**
 * Scroll progress (0..1) of a tall element whose inner panel is `position: sticky`:
 * 0 when the element's top reaches the top of the viewport, 1 when its bottom reaches
 * the bottom. With `disabled` (reduced motion) it returns 1 so the final state is shown.
 */
export function useScrollProgress(ref, disabled = false) {
  const [progress, setProgress] = useState(disabled ? 1 : 0);

  useEffect(() => {
    if (disabled) {
      setProgress(1);
      return undefined;
    }
    let raf = 0;
    const update = () => {
      raf = 0;
      const el = ref.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const total = rect.height - window.innerHeight;
      const next = total > 0 ? clamp01(-rect.top / total) : 1;
      const rounded = Math.round(next * 1000) / 1000;
      setProgress((prev) => (prev === rounded ? prev : rounded));
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(update);
    };
    update();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
      if (raf) cancelAnimationFrame(raf);
    };
  }, [ref, disabled]);

  return progress;
}

export const seg = (p, a, b) => clamp01((p - a) / (b - a));
export const easeOut = (t) => 1 - (1 - t) ** 3;
