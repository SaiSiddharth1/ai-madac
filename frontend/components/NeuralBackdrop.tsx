"use client";

/**
 * Lightweight static ambient gradient backdrop (zero continuous RAF/canvas repaints).
 * Keeps the obsidian depth aesthetic while ensuring silky 60fps rendering on all GPUs.
 */
export default function NeuralBackdrop() {
  return (
    <div
      aria-hidden="true"
      className="fixed inset-0 pointer-events-none z-0 overflow-hidden"
    >
      <div
        className="absolute -top-32 -left-24 w-[560px] h-[560px] rounded-full opacity-35"
        style={{
          background: "radial-gradient(circle, rgba(99, 102, 241, 0.35) 0%, transparent 68%)",
        }}
      />
      <div
        className="absolute -top-24 right-0 w-[480px] h-[480px] rounded-full opacity-30"
        style={{
          background: "radial-gradient(circle, rgba(6, 182, 212, 0.28) 0%, transparent 68%)",
        }}
      />
      <div
        className="absolute bottom-[-180px] left-1/3 w-[640px] h-[640px] rounded-full opacity-20"
        style={{
          background: "radial-gradient(circle, rgba(79, 70, 229, 0.3) 0%, transparent 70%)",
        }}
      />
    </div>
  );
}
