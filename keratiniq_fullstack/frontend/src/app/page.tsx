"use client";

import Link from "next/link";
import Navbar from "@/components/Navbar";
import { useAuth } from "@/lib/auth";

export default function Home() {
  const { user } = useAuth();

  return (
    <>
      <Navbar />
      <main className="max-w-5xl mx-auto px-4 py-20 text-center">
        <h1 className="text-4xl font-bold text-brand mb-4">
          AI Hair-Condition Diagnostics
        </h1>
        <p className="text-gray-600 max-w-xl mx-auto mb-8">
          Upload a scalp or hair image and get an instant condition assessment,
          hairfall-risk level, and a personalized product routine — backed by a
          CNN + gradient-boosting model.
        </p>
        <div className="flex gap-3 justify-center">
          <Link
            href={user ? "/analyze" : "/login"}
            className="bg-brand text-white px-6 py-3 rounded-lg font-medium hover:bg-brand-dark"
          >
            {user ? "Analyze an Image" : "Get Started"}
          </Link>
        </div>

        <div className="grid md:grid-cols-3 gap-6 mt-20 text-left">
          {[
            ["10 conditions", "Classifies alopecia, telogen effluvium, psoriasis, and more from a single image."],
            ["Personalized routine", "Maps each diagnosis to a matched product routine, with dermatologist referral for medical cases."],
            ["Your history & analytics", "Every scan is saved so you can track patterns and the model's confidence over time."],
          ].map(([title, body]) => (
            <div key={title} className="bg-white rounded-xl p-5 border border-gray-200">
              <h3 className="font-semibold text-brand mb-2">{title}</h3>
              <p className="text-sm text-gray-600">{body}</p>
            </div>
          ))}
        </div>
      </main>
    </>
  );
}
