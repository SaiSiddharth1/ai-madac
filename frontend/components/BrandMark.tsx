"use client";

import { motion, useReducedMotion } from "framer-motion";

interface BrandMarkProps {
  size?: number;
}

export default function BrandMark({ size = 34 }: BrandMarkProps) {
  const shouldReduceMotion = useReducedMotion();

  return (
    <div
      style={{ width: size, height: size }}
      className="relative flex items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 via-blue-500 to-cyan-400 shadow-[0_6px_20px_rgba(99,102,241,0.38)] shrink-0"
      aria-hidden="true"
    >
      <svg
        width={Math.round(size * 0.62)}
        height={Math.round(size * 0.62)}
        viewBox="0 0 24 24"
        fill="none"
        className="text-white"
      >
        <motion.path
          d="M12 3L21 19H3L12 3Z"
          stroke="currentColor"
          strokeWidth="2.1"
          strokeLinecap="round"
          strokeLinejoin="round"
          initial={shouldReduceMotion ? { pathLength: 1, opacity: 1 } : { pathLength: 0, opacity: 0.4 }}
          animate={{ pathLength: 1, opacity: 1 }}
          transition={{ duration: 1.1, ease: [0.16, 1, 0.3, 1] }}
        />
        <motion.circle
          cx="12"
          cy="14"
          r="2"
          fill="currentColor"
          initial={shouldReduceMotion ? { scale: 1, opacity: 1 } : { scale: 0, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          transition={{ delay: 0.45, type: "spring", stiffness: 360, damping: 20 }}
        />
      </svg>
    </div>
  );
}
