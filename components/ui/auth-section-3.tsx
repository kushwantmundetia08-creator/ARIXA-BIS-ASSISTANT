"use client";

import { useState } from "react";
import type { ReactNode } from "react";
import { FlutedGlass } from "@paper-design/shaders-react";
import { 
  Search, 
  Mic, 
  MapPin, 
  ShieldCheck, 
  FileText, 
  CheckCircle2, 
  ExternalLink,
  ArrowRight
} from "lucide-react";
import { motion } from "motion/react";

interface AuthSectionProps {
  onSearch?: (query: string) => void;
  onOpenVoice?: () => void;
  onOpenLabs?: () => void;
}

const quickStandards = [
  { label: "IS 4151", desc: "Helmets" },
  { label: "IS 2062", desc: "Structural Steel" },
  { label: "IS 10500", desc: "Drinking Water" },
  { label: "IS 269", desc: "Portland Cement" },
];

export default function AuthSectionThree({
  onSearch,
  onOpenVoice,
  onOpenLabs,
}: AuthSectionProps) {
  const [productQuery, setProductQuery] = useState("Protective Motorcycle Helmets");
  const [standardCode, setStandardCode] = useState("IS 4151:2015");
  const [selectedScheme, setSelectedScheme] = useState("Scheme I (ISI Mark)");

  const handleLookup = (e: React.FormEvent) => {
    e.preventDefault();
    if (onSearch) {
      onSearch(productQuery);
    }
  };

  return (
    <section className="min-h-screen bg-[#050505] p-3 text-white antialiased [font-synthesis:none]">
      <div className="grid min-h-[calc(100vh-1.5rem)] gap-6 lg:grid-cols-[0.94fr_1.06fr]">
        
        {/* Left Side - Interactive Query & BIS Standards Console */}
        <div className="flex min-h-[760px] items-center justify-center rounded-2xl border border-white/5 bg-[#0a0a0c] px-6 py-12 lg:min-h-0 lg:px-14 lg:py-20 xl:px-20">
          <div className="mx-auto w-full max-w-[480px]">
            
            {/* Hackathon Badges */}
            <div className="flex flex-wrap items-center gap-2 mb-4">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-blue-500/30 bg-blue-500/10 px-3 py-1 text-xs font-semibold text-blue-400">
                <span className="size-1.5 rounded-full bg-blue-400 animate-pulse" />
                SIH 26107
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-400">
                <ShieldCheck className="size-3.5" />
                RAG Grounded in BIS Dataset
              </span>
            </div>

            {/* Title & Description */}
            <div>
              <h1 className="text-3xl font-medium tracking-tight sm:text-4xl text-white">
                Find &amp; Verify BIS Standards
              </h1>
              <p className="mt-2 text-sm text-white/50 leading-relaxed">
                Check applicable Indian Standards (IS), mandatory certification schemes, and testing requirements before manufacturing, importing, or selling.
              </p>
            </div>

            {/* Quick Action Navigation */}
            <div className="mt-7 grid gap-3 sm:grid-cols-2 sm:gap-4">
              <button
                type="button"
                onClick={onOpenVoice}
                className="flex h-11 w-full min-w-0 items-center justify-center gap-2 rounded-xl border border-white/10 bg-white/5 px-4 text-sm font-medium text-white transition-all hover:bg-white/10 hover:border-white/20"
              >
                <Mic className="size-4 text-blue-400" />
                <span className="whitespace-nowrap">Voice Search</span>
              </button>
              <button
                type="button"
                onClick={onOpenLabs}
                className="flex h-11 w-full min-w-0 items-center justify-center gap-2 rounded-xl border border-white/10 bg-white/5 px-4 text-sm font-medium text-white transition-all hover:bg-white/10 hover:border-white/20"
              >
                <MapPin className="size-4 text-emerald-400" />
                <span className="whitespace-nowrap">Nearby Labs Map</span>
              </button>
            </div>

            <div className="my-6 flex items-center gap-4 text-xs font-medium text-white/30">
              <div className="h-px flex-1 bg-white/10" />
              or lookup by product details
              <div className="h-px flex-1 bg-white/10" />
            </div>

            {/* Form */}
            <form onSubmit={handleLookup} className="space-y-4">
              <InputField
                label="Product Name / Keyword"
                value={productQuery}
                setValue={setProductQuery}
                placeholder="e.g. Helmet, Cement, LED Bulb"
                icon={<Search className="size-4 text-white/40" />}
              />

              <div className="grid gap-4 sm:grid-cols-2">
                <InputField
                  label="Indian Standard (IS Code)"
                  value={standardCode}
                  setValue={setStandardCode}
                  placeholder="e.g. IS 4151"
                  icon={<FileText className="size-4 text-white/40" />}
                />

                <div className="space-y-1.5 text-left w-full">
                  <label className="text-xs font-semibold text-white/60">
                    Certification Scheme
                  </label>
                  <select
                    value={selectedScheme}
                    onChange={(e) => setSelectedScheme(e.target.value)}
                    className="flex h-11 w-full rounded-xl border border-white/10 bg-white/5 px-3.5 text-sm text-white outline-none transition-colors hover:border-white/20 focus:border-blue-500"
                  >
                    <option value="Scheme I (ISI Mark)" className="bg-[#111]">Scheme I (ISI Mark)</option>
                    <option value="Scheme II (CRS Scheme)" className="bg-[#111]">Scheme II (CRS - IT Goods)</option>
                    <option value="Scheme IV (CoC)" className="bg-[#111]">Scheme IV (CoC)</option>
                    <option value="FSSAI Scheme" className="bg-[#111]">FSSAI (Food Standards)</option>
                  </select>
                </div>
              </div>

              {/* Quick Standards Chips */}
              <div className="space-y-2 pt-1">
                <span className="text-xs text-white/40">Popular Indian Standards:</span>
                <div className="flex flex-wrap gap-2">
                  {quickStandards.map((item) => (
                    <button
                      key={item.label}
                      type="button"
                      onClick={() => {
                        setProductQuery(item.desc);
                        setStandardCode(item.label);
                      }}
                      className="rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-1 text-xs text-white/70 hover:border-blue-500/50 hover:bg-blue-500/10 hover:text-white transition-colors"
                    >
                      <strong className="text-blue-400 font-mono">{item.label}</strong> · {item.desc}
                    </button>
                  ))}
                </div>
              </div>

              {/* Verified Checklist */}
              <div className="space-y-2.5 pt-2 text-xs leading-5 text-white/40 sm:text-[13px]">
                <div className="flex items-center gap-2 text-white/60">
                  <CheckCircle2 className="size-4 text-blue-400 shrink-0" />
                  <span>Cross-checked against latest gazette notifications &amp; QCOs</span>
                </div>
                <div className="flex items-center gap-2 text-white/60">
                  <CheckCircle2 className="size-4 text-emerald-400 shrink-0" />
                  <span>Direct grounding with official Bureau of Indian Standards dataset</span>
                </div>
              </div>

              {/* Submit CTA */}
              <button
                type="submit"
                className="mt-6 flex h-11 w-full items-center justify-center gap-2 rounded-xl bg-white text-sm font-semibold text-black shadow-lg transition-all hover:bg-white/90 active:scale-[0.99]"
              >
                <span>Lookup Applicable Standards</span>
                <ArrowRight className="size-4" />
              </button>
            </form>
          </div>
        </div>

        {/* Right Side - Marketing Testimonial, Fluted Glass & 3D Tilted Mockup */}
        <div className="relative flex min-h-[720px] flex-col overflow-hidden rounded-2xl bg-gradient-to-b from-black via-[#08080a] to-[#050505] p-8 text-white sm:p-12 lg:min-h-0 lg:p-16 border border-white/5">
          
          {/* Background Fluted Glass Shader */}
          <div className="absolute inset-0 z-0 pointer-events-none opacity-40">
            <FlutedGlass
              size={0.89}
              shape="lines"
              angle={0}
              distortionShape="prism"
              distortion={0.5}
              shift={0}
              blur={0}
              edges={0.25}
              stretch={0}
              scale={1.11}
              fit="cover"
              highlights={0.1}
              shadows={0.2}
              grainMixer={0.1}
              grainOverlay={0.1}
              colorBack="#00000000"
              colorHighlight="#FFFFFF"
              colorShadow="#000000"
              className="w-full h-full bg-transparent"
            />
          </div>

          <div className="relative z-10 h-full w-full">
            <div className="max-w-[480px] lg:pt-8">
              <motion.div
                initial={{ opacity: 0, y: 12, filter: "blur(6px)" }}
                whileInView={{ opacity: 1, y: 0, filter: "blur(0px)" }}
                viewport={{ once: true, margin: "-10%" }}
                transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
                className="flex items-center gap-4"
              >
                <div className="size-11 shrink-0 rounded-full border border-blue-500/30 bg-blue-500/10 flex items-center justify-center font-bold text-blue-400">
                  AR
                </div>
                <div>
                  <div className="font-semibold leading-tight text-white flex items-center gap-2">
                    Arixa AI
                    <span className="text-[10px] bg-blue-500/20 text-blue-300 px-2 py-0.5 rounded-full font-mono">
                      SIH 2026
                    </span>
                  </div>
                  <div className="mt-0.5 text-xs text-white/50">
                    Bureau of Indian Standards Assistant · Team Arixa
                  </div>
                </div>
              </motion.div>

              <motion.blockquote
                initial={{ opacity: 0, y: 18, filter: "blur(8px)" }}
                whileInView={{ opacity: 1, y: 0, filter: "blur(0px)" }}
                viewport={{ once: true, margin: "-10%" }}
                transition={{
                  duration: 0.8,
                  delay: 0.12,
                  ease: [0.22, 1, 0.36, 1],
                }}
                className="mt-7 text-2xl font-light leading-snug tracking-[-0.035em] text-white/90 sm:text-3xl lg:text-[32px]"
              >
                “Eliminating compliance guesswork for Indian manufacturers with verified, grounded BIS standards.”
              </motion.blockquote>
            </div>

            {/* Tilted 3D Mockup Container */}
            <div className="mt-10 w-full translate-y-[24%] overflow-hidden rounded-2xl border border-white/15 bg-black/80 p-2.5 shadow-[0_30px_90px_rgba(0,0,0,0.7)] backdrop-blur-2xl sm:translate-y-[22%] lg:absolute lg:left-[12%] lg:-bottom-28 lg:mt-0 lg:w-[105%] lg:max-w-none lg:origin-bottom-left lg:translate-y-0 lg:-rotate-3 xl:left-[14%] xl:-bottom-[140px] xl:w-[108%]">
              <motion.div
                initial={{ opacity: 0, y: 72, filter: "blur(10px)" }}
                whileInView={{ opacity: 1, y: 0, filter: "blur(0px)" }}
                viewport={{ once: true, margin: "-10%" }}
                transition={{
                  duration: 1,
                  delay: 0.22,
                  ease: [0.16, 1, 0.3, 1],
                }}
                className="overflow-hidden rounded-xl border border-white/10 bg-[#0a0a0d]"
              >
                {/* Browser Top Bar */}
                <div className="flex items-center gap-1.5 border-b border-white/10 bg-black/60 px-4 py-3 select-none">
                  <div className="size-2 rounded-full bg-red-500/70" />
                  <div className="size-2 rounded-full bg-yellow-500/70" />
                  <div className="size-2 rounded-full bg-emerald-500/70" />
                  <span className="ml-4 text-[10px] font-mono tracking-wider text-white/40 flex items-center gap-1.5">
                    <ShieldCheck className="size-3 text-blue-400" />
                    arixa.gov.in/standards-navigator
                  </span>
                </div>

                {/* Mockup Preview UI */}
                <div className="p-6 bg-gradient-to-b from-[#0f1117] to-[#07080a] text-left space-y-4">
                  <div className="flex items-center justify-between border-b border-white/10 pb-3">
                    <div>
                      <span className="text-[11px] font-mono text-blue-400">STANDARD RECORD</span>
                      <h3 className="text-base font-semibold text-white">IS 4151 : 2015</h3>
                      <p className="text-xs text-white/50">Protective Helmets for Motorcycle Riders</p>
                    </div>
                    <span className="px-2.5 py-1 text-xs font-semibold rounded-full bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
                      Mandatory QCO
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-3 text-xs">
                    <div className="rounded-lg border border-white/5 bg-white/[0.02] p-3">
                      <span className="text-white/40 block text-[10px]">CERTIFICATION</span>
                      <strong className="text-white">Scheme I (ISI Mark)</strong>
                    </div>
                    <div className="rounded-lg border border-white/5 bg-white/[0.02] p-3">
                      <span className="text-white/40 block text-[10px]">TESTING SAMPLES</span>
                      <strong className="text-white">Impact &amp; Retention Test</strong>
                    </div>
                  </div>

                  <div className="rounded-lg border border-blue-500/20 bg-blue-500/5 p-3 flex items-center justify-between text-xs text-blue-300">
                    <span className="flex items-center gap-1.5">
                      <MapPin className="size-3.5 text-blue-400" />
                      14 Recognized Labs active near your location
                    </span>
                    <span className="font-semibold flex items-center gap-1 hover:underline cursor-pointer">
                      View Route <ExternalLink className="size-3" />
                    </span>
                  </div>
                </div>

              </motion.div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

function InputField({
  label,
  placeholder,
  value,
  setValue,
  icon,
}: {
  label: string;
  placeholder: string;
  value: string;
  setValue: (val: string) => void;
  icon?: ReactNode;
}) {
  return (
    <div className="space-y-1.5 text-left w-full">
      <label className="text-xs font-semibold text-white/60">
        {label}
      </label>
      <div className="relative flex h-11 items-center rounded-xl border border-white/10 bg-white/5 px-3.5 transition-colors focus-within:border-blue-500 focus-within:bg-white/[0.07]">
        {icon && <span className="mr-2.5">{icon}</span>}
        <input
          type="text"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          placeholder={placeholder}
          className="w-full bg-transparent text-sm text-white outline-none placeholder:text-white/30"
        />
      </div>
    </div>
  );
}
