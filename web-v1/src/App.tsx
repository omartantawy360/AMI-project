import { useEffect } from 'react';
import EditorialNavbar from './components/flagship/EditorialNavbar';
import BlueprintIntro from './components/flagship/BlueprintIntro';
import HeroRunway3D from './components/flagship/HeroRunway3D';
import TimeIsMuscleSection from './components/flagship/TimeIsMuscleSection';
import ManifestoWordwall from './components/flagship/ManifestoWordwall';
import ClinicalFoldersSection from './components/flagship/ClinicalFoldersSection';
import LiquidXraySection from './components/flagship/LiquidXraySection';
import AdaptiveProtocolSection from './components/flagship/AdaptiveProtocolSection';
import EcgLabSection from './components/flagship/EcgLabSection';
import GradCamViewer from './components/flagship/GradCamViewer';
import FeatureAtlasSection from './components/flagship/FeatureAtlasSection';
import JudgeSandboxSection from './components/flagship/JudgeSandboxSection';
import BenchmarksSection from './components/flagship/BenchmarksSection';
import DesignSystemAccordion from './components/flagship/DesignSystemAccordion';
import TruthWordwall from './components/flagship/TruthWordwall';
import MonumentalFooter from './components/flagship/MonumentalFooter';
import { bootFlagshipEngine } from './engine/flagshipEngine';

export default function App() {
  useEffect(() => {
    bootFlagshipEngine();
  }, []);

  return (
    <>
      <EditorialNavbar />
      <BlueprintIntro />
      <HeroRunway3D />
      <TimeIsMuscleSection />
      <ManifestoWordwall />
      <ClinicalFoldersSection />
      <LiquidXraySection />
      <AdaptiveProtocolSection />
      <EcgLabSection />
      <GradCamViewer />
      <FeatureAtlasSection />
      <JudgeSandboxSection />
      <BenchmarksSection />
      <DesignSystemAccordion />
      <TruthWordwall />
      <MonumentalFooter />
    </>
  );
}
