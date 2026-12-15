"use client";

import { createContext, type ReactNode, useContext, useEffect, useRef, useState } from "react";

import { AgentThread, type CopilotFormsProps, useGatewayAgent } from "@/app/GatewayAgent";
import { fetchCopilotForms } from "@/lib/copilotForms";

type CopilotContextValue = {
  agent: ReturnType<typeof useGatewayAgent>;
  effectiveForms: CopilotFormsProps | undefined;
  setPageCopilotForms: (forms: CopilotFormsProps | undefined) => void;
};

const CopilotContext = createContext<CopilotContextValue | null>(null);

export function CopilotProvider({ children }: { children: ReactNode }) {
  const [pageCopilotForms, setPageCopilotForms] = useState<CopilotFormsProps | undefined>(undefined);
  const [fetchedForms, setFetchedForms] = useState<CopilotFormsProps | undefined>(undefined);
  const fetchingRef = useRef(false);

  const effectiveForms = pageCopilotForms ?? fetchedForms;
  const agent = useGatewayAgent(effectiveForms);

  useEffect(() => {
    if (effectiveForms || fetchingRef.current) return;
    if (!agent.copilotOpen && !agent.busy && agent.turns.length === 0) return;
    fetchingRef.current = true;
    void fetchCopilotForms()
      .then((forms) => setFetchedForms(forms))
      .finally(() => {
        fetchingRef.current = false;
      });
  }, [effectiveForms, agent.copilotOpen, agent.busy, agent.turns.length]);

  useEffect(() => {
    document.body.classList.toggle("copilot-open", agent.copilotOpen);
    return () => document.body.classList.remove("copilot-open");
  }, [agent.copilotOpen]);

  return (
    <CopilotContext.Provider value={{ agent, effectiveForms, setPageCopilotForms }}>
      {children}
    </CopilotContext.Provider>
  );
}

export function CopilotSidebar() {
  const { agent, effectiveForms } = useCopilot();
  return <AgentThread agent={agent} copilotForms={effectiveForms} />;
}

export function useCopilot(): CopilotContextValue {
  const ctx = useContext(CopilotContext);
  if (!ctx) throw new Error("useCopilot must be used inside CopilotProvider");
  return ctx;
}
