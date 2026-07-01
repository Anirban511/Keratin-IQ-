"use client";

import { useState, useEffect } from "react";
import { useRouter } from "next/navigation";
import Navbar from "@/components/Navbar";
import { useAuth } from "@/lib/auth";
import { api, Analytics } from "@/lib/api";
import { BarChart, Bar, XAxis, YAxis, ResponsiveContainer, Cell } from "recharts";

const COLORS = ["#1A4D7A", "#2E7D7D", "#3a8fa8", "#5aa9bd", "#7cc0cf"];

export default function AnalyticsPage() {
  const { user, loading } = useAuth();
  const router = useRouter();
  const [data, setData] = useState<Analytics | null>(null);
  const [busy, setBusy] = useState(true);

  useEffect(() => {
    if (!loading && !user) { router.push("/login"); return; }
    if (user) api.analytics().then(setData).finally(() => setBusy(false));
  }, [loading, user, router]);

  if (loading || !user) return null;

  const chartData = data
    ? Object.entries(data.distribution).map(([condition, share]) => ({
        condition: condition.length > 18 ? condition.slice(0, 16) + "…" : condition,
        share: Math.round(share * 100),
      }))
    : [];

  return (
    <>
      <Navbar />
      <main className="max-w-3xl mx-auto px-4 py-10">
        <h1 className="text-2xl font-bold text-brand mb-1">Your Analytics</h1>
        <p className="text-sm text-gray-500 mb-6">
          Descriptive stats over your real scans — nothing simulated.
        </p>

        {busy ? (
          <p className="text-gray-500">Loading…</p>
        ) : !data || data.total_scans === 0 ? (
          <p className="text-gray-500">No scans yet. Analyze some images first.</p>
        ) : (
          <div className="space-y-6">
            {/* KPIs */}
            <div className="grid grid-cols-3 gap-4">
              <Kpi label="Total Scans" value={String(data.total_scans)} />
              <Kpi label="Mean Confidence" value={`${(data.mean_confidence * 100).toFixed(0)}%`} />
              <Kpi label="Low-Confidence" value={`${(data.low_confidence_share * 100).toFixed(0)}%`} />
            </div>

            {/* distribution chart */}
            <div className="bg-white rounded-xl border border-gray-200 p-6">
              <h3 className="font-semibold mb-4 text-sm">Condition Distribution</h3>
              <ResponsiveContainer width="100%" height={Math.max(200, chartData.length * 38)}>
                <BarChart data={chartData} layout="vertical" margin={{ left: 20, right: 30 }}>
                  <XAxis type="number" hide domain={[0, 100]} />
                  <YAxis type="category" dataKey="condition" width={120} tick={{ fontSize: 11 }} />
                  <Bar dataKey="share" radius={[0, 4, 4, 0]} label={{ position: "right", formatter: (v: number) => `${v}%`, fontSize: 11 }}>
                    {chartData.map((_, i) => (
                      <Cell key={i} fill={COLORS[i % COLORS.length]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <p className="text-xs text-gray-400 mt-2">
                Which conditions appear most often in your scans.
              </p>
            </div>

            {/* per-class table */}
            <div className="bg-white rounded-xl border border-gray-200 p-6">
              <h3 className="font-semibold mb-4 text-sm">Per-Condition Detail</h3>
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-left text-gray-500 border-b border-gray-100">
                    <th className="pb-2">Condition</th>
                    <th className="pb-2 text-right">Count</th>
                    <th className="pb-2 text-right">Avg Confidence</th>
                  </tr>
                </thead>
                <tbody>
                  {data.per_class.map((p) => (
                    <tr key={p.condition} className="border-b border-gray-50">
                      <td className="py-2">{p.condition}</td>
                      <td className="py-2 text-right">{p.count}</td>
                      <td className="py-2 text-right">{(p.avg_confidence * 100).toFixed(0)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </main>
    </>
  );
}

function Kpi({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-white rounded-xl border border-gray-200 p-4 text-center">
      <p className="text-xs text-gray-500">{label}</p>
      <p className="text-xl font-bold text-brand">{value}</p>
    </div>
  );
}
