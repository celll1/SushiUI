import type { EpochBoundary, ResumeMarker } from "@/utils/api";
import { boundaryLabel, coincidentResume } from "@/utils/trainingEpochs";

export default function TrainingChartMarkers({epochs, resumes, toX, top, height, left, right}: {
  epochs: EpochBoundary[]; resumes: ResumeMarker[]; toX: (step: number) => number;
  top: number; height: number; left: number; right: number;
}) {
  const visible = (step: number) => toX(step) >= left && toX(step) <= right;
  const label = (step: number) => toX(step) > (left + right) / 2
    ? {x: toX(step) - 3, textAnchor: "end" as const}
    : {x: toX(step) + 3, textAnchor: "start" as const};
  const description = (step: number) => [
    ...epochs.filter(b => Math.abs(toX(b.step) - toX(step)) < 3).map(boundaryLabel),
    ...resumes.filter(m => Math.abs(toX(m.step) - toX(step)) < 3).map(m => `Resume ${m.resume_seq}`),
    `step ${step}`,
  ].join(" · ");
  return <>
    {epochs.filter(b => visible(b.step)).map((b, i) => <g key={`epoch-${i}`}>
      <title>{description(b.step)}</title>
      <line x1={toX(b.step)} x2={toX(b.step)} y1={top} y2={top + height}
        stroke="#67e8f9" strokeWidth={coincidentResume(b.step, resumes, toX) ? 5 : 1}
        strokeDasharray="3 3" opacity={0.85} />
      <text {...label(b.step)} y={top + 9} fontSize={9} fill="#67e8f9">{boundaryLabel(b)}</text>
    </g>)}
    {resumes.filter(m => visible(m.step)).map((m, i) => <g key={`resume-${i}`}>
      <title>{description(m.step)}</title>
      <line x1={toX(m.step)} x2={toX(m.step)} y1={top} y2={top + height}
        stroke="#f59e0b" strokeWidth={1.5} opacity={0.8} />
      <text {...label(m.step)} y={top + height - 2} fontSize={8} fill="#fbbf24">R{m.resume_seq}</text>
    </g>)}
  </>;
}
