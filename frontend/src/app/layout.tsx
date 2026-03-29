import type { Metadata } from 'next';
import '../styles/globals.css';
import { Providers } from './providers';

export const metadata: Metadata = {
  title: 'Velmora — Institutional Analytics',
  description: 'Institutional ownership behavior analytics after IPOs',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="bg-void text-ink antialiased">
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
