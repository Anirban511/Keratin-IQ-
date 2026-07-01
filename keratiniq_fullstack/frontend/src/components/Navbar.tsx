"use client";

import Link from "next/link";
import { useAuth } from "@/lib/auth";
import { useRouter } from "next/navigation";

export default function Navbar() {
  const { user, logout } = useAuth();
  const router = useRouter();

  return (
    <nav className="bg-white border-b border-gray-200 sticky top-0 z-10">
      <div className="max-w-5xl mx-auto px-4 h-14 flex items-center justify-between">
        <Link href="/" className="font-bold text-brand text-lg">
          KeratinIQ
        </Link>
        <div className="flex items-center gap-4 text-sm">
          {user ? (
            <>
              <Link href="/analyze" className="text-gray-600 hover:text-brand">Analyze</Link>
              <Link href="/history" className="text-gray-600 hover:text-brand">History</Link>
              <Link href="/analytics" className="text-gray-600 hover:text-brand">Analytics</Link>
              <button
                onClick={() => { logout(); router.push("/"); }}
                className="text-gray-500 hover:text-red-600"
              >
                Logout
              </button>
            </>
          ) : (
            <Link href="/login" className="text-brand font-medium">Login</Link>
          )}
        </div>
      </div>
    </nav>
  );
}
