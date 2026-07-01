"use client";

import { useState, useEffect } from "react";
import { useRouter } from "next/navigation";
import Navbar from "@/components/Navbar";
import { useAuth } from "@/lib/auth";
import { api, ScanResult } from "@/lib/api";

const RISK_COLOR: Record<string, string> = {
  low: "text-green-600 bg-green-50",
  medium: "text-amber-600 bg-amber-50",
  high: "text-red-600 bg-red-50",
};

export default function AnalyzePage() {
  const { user, loading } = useAuth();
  const router = useRouter();
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string>("");
  const [result, setResult] = useState<ScanResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  // redirect if not logged in
  useEffect(() => {
    if (!loading && !user) router.push("/login");
  }, [loading, user, router]);

  const onSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
    setError("");
  };

  const analyze = async () => {
    if (!file) return;
    setBusy(true);
    setError("");
    try {
      const res = await api.analyze(file);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed");
    } finally {
      setBusy(false);
    }
  };

  if (loading || !user) return null;

  return (
    <>
      <Navbar />
      <main className="max-w-3xl mx-auto px-4 py-10">
        <h1 className="text-2xl font-bold text-brand mb-6">Analyze Hair Image</h1>

        {/* upload */}
        <div className="bg-white rounded-xl border border-gray-200 p-6 mb-6">
          <input
            type="file" accept="image/png,image/jpeg,image/webp"
            onChange={onSelect}
            className="block w-full text-sm text-gray-600 file:mr-4 file:py-2 file:px-4
                       file:rounded-lg file:border-0 file:bg-brand file:text-white
                       hover:file:bg-brand-dark"
          />
          {preview && (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={preview} alt="preview" className="mt-4 max-h-64 rounded-lg mx-auto" />
          )}
          {file && (
            <button
              onClick={analyze} disabled={busy}
              className="mt-4 w-full bg-brand text-white py-2.5 rounded-lg font-medium hover:bg-brand-dark disabled:opacity-50"
            >
              {busy ? "Analyzing…" : "Analyze"}
            </button>
          )}
          {error && <p className="text-sm text-red-600 mt-3">{error}</p>}
        </div>

        {/* result */}
        {result && (
          <div className="space-y-6">
            {/* diagnosis */}
            <div className="bg-white rounded-xl border border-gray-200 p-6">
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-lg font-semibold">{result.predicted_display}</h2>
                <span className={`text-xs font-medium px-2.5 py-1 rounded-full ${RISK_COLOR[result.risk]}`}>
                  {result.risk.toUpperCase()} RISK
                </span>
              </div>
              <div className="grid grid-cols-3 gap-4 text-center">
                <Stat label="Confidence" value={`${(result.confidence * 100).toFixed(0)}%`} />
                <Stat label="Keratin Score" value={result.keratin_score ? `${result.keratin_score}/100` : "—"} />
                <Stat label="Hairfall Risk" value={result.risk} />
              </div>

              {result.needs_dermatologist && (
                <div className="mt-4 bg-amber-50 border-l-4 border-amber-500 p-3 text-sm text-amber-800 rounded">
                  ⚕️ This condition typically needs a dermatologist&apos;s care. The
                  products below are supportive only, not a substitute for medical treatment.
                </div>
              )}
            </div>

            {/* keratin structural breakdown */}
            {result.keratin && (
              <div className="bg-white rounded-xl border border-gray-200 p-6">
                <div className="flex items-center justify-between mb-4">
                  <h3 className="font-semibold">Keratin Structural Analysis</h3>
                  <span className="text-xs text-gray-400">
                    {result.keratin.source === "opencv" ? "OpenCV measured" : "estimated"}
                  </span>
                </div>
                <div className="flex items-center gap-4 mb-5">
                  <div className="text-3xl font-bold text-brand">
                    {result.keratin.score}
                    <span className="text-base text-gray-400">/100</span>
                  </div>
                  <p className="text-sm text-gray-500">
                    Composite structural health score from the strand image.
                  </p>
                </div>
                <div className="space-y-3">
                  <KeratinBar label="Thickness" value={result.keratin.thickness} />
                  <KeratinBar label="Cuticle integrity" value={result.keratin.cuticle} />
                  <KeratinBar label="Breakage resistance" value={result.keratin.breakage} />
                </div>
                <p className="text-xs text-gray-400 mt-4">
                  These come from classical image analysis (distance transform, Gabor
                  texture, skeleton endpoints), independent of the condition classifier.
                </p>
              </div>
            )}

            {/* recommendation */}
            <div className="bg-white rounded-xl border border-gray-200 p-6">
              <h3 className="font-semibold mb-4">Recommended Routine</h3>
              <div className="space-y-3">
                {result.recommendation.items.map((item) => (
                  <div key={item.category} className="flex items-start justify-between border-b border-gray-100 pb-3">
                    <div className="flex-1">
                      <p className="font-medium text-sm">{item.name}</p>
                      <p className="text-xs text-gray-500">{item.brand} · {item.category}</p>
                      <p className="text-xs text-gray-400 mt-1">{item.reasons.join(" · ")}</p>
                    </div>
                    <div className="text-right ml-4">
                      <p className="font-semibold">₹{item.price}</p>
                      <p className="text-xs text-brand-light">{(item.fit_score * 100).toFixed(0)}% fit</p>
                    </div>
                  </div>
                ))}
              </div>
              <div className="flex justify-between items-center mt-4 pt-2">
                <span className="font-semibold">Total routine</span>
                <span className="text-lg font-bold text-brand">
                  ₹{result.recommendation.total_price}
                </span>
              </div>
            </div>
          </div>
        )}
      </main>
    </>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-gray-50 rounded-lg py-3">
      <p className="text-xs text-gray-500">{label}</p>
      <p className="font-semibold text-brand capitalize">{value}</p>
    </div>
  );
}

function KeratinBar({ label, value }: { label: string; value: number }) {
  const color = value >= 70 ? "bg-green-500" : value >= 45 ? "bg-amber-500" : "bg-red-500";
  return (
    <div>
      <div className="flex justify-between text-xs mb-1">
        <span className="text-gray-600">{label}</span>
        <span className="font-medium text-gray-700">{value.toFixed(0)}/100</span>
      </div>
      <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
        <div className={`h-full ${color} rounded-full transition-all`}
             style={{ width: `${Math.min(100, value)}%` }} />
      </div>
    </div>
  );
}
