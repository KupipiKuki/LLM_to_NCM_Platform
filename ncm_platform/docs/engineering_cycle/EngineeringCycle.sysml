package EngineeringCycle {
    private import ScalarValues::*;

    part def Architect {
        doc /* Supervises the driving model, owns the SysML baseline, and issues phase decisions. */
    }
    part def WorkflowAuditor {
        doc /* Independently checks baseline, repository scope, evidence and workflow compliance. */
    }
    part def PreparationGroup;
    part def ImplementationGroup;
    part def ProjectSmeGroup {
        doc /* Authors oracles and checks independently, and signs QA/QC evidence. */
    }
    part def SpecialistFactory;
    part def RepoEventMonitor;
    part def EvidenceStore;

    item def PhaseBaseline {
        attribute gitSha : String;
        attribute modelSha256 : String;
        attribute phaseId : String;
        attribute requirementIds : String[1..*];
    }
    item def PhaseHandoff {
        attribute eventId : String;
        attribute phaseId : String;
        attribute baselineGitSha : String;
    }
    item def EvidenceBundle {
        attribute subjectGitSha : String;
        attribute manifestSha256 : String;
        attribute requirementIds : String[1..*];
    }
    item def SpecialistCandidate {
        attribute adapterId : String;
        attribute adapterVersion : String;
        attribute corpusSha256 : String;
        attribute previousRegistrySha256 : String;
    }

    attribute def ValidStart;
    attribute def IntakeAcknowledged;
    attribute def EvidenceSubmitted;
    attribute def ChangesRequired;
    attribute def ResumeApproved;
    attribute def PhaseAccepted;
    attribute def ProjectCompleteConfirmed;

    state def ProjectLifecycle {
        doc /* The controller checks event authentication, sequencing and evidence preconditions.
                See the handoff protocol for transition guards and idempotency. */
        first start then waitingForStart;

        state waitingForStart;
        state waitingForAcknowledgment;
        state executingPhase;
        state reviewingEvidence;
        state reworkRequired;
        state phaseAccepted;
        state projectComplete;

        transition receiveStart first waitingForStart accept ValidStart then waitingForAcknowledgment;
        transition receiveNextStart first phaseAccepted accept ValidStart then waitingForAcknowledgment;
        transition beginPhase first waitingForAcknowledgment accept IntakeAcknowledged then executingPhase;
        transition requestReview first executingPhase accept EvidenceSubmitted then reviewingEvidence;
        transition requestRework first reviewingEvidence accept ChangesRequired then reworkRequired;
        transition resumePhase first reworkRequired accept ResumeApproved then executingPhase;
        transition acceptPhase first reviewingEvidence accept PhaseAccepted then phaseAccepted;
        transition closeProject first phaseAccepted accept ProjectCompleteConfirmed then projectComplete;
    }

    action def PhaseDelivery {
        in item baseline : PhaseBaseline;
        in item handoff : PhaseHandoff;
        out item evidence : EvidenceBundle;

        action validateHandoff;
        action prepareWork;
        action implementWork;
        action runIndependentQa;
        action runWorkflowAudit;
        action assembleEvidence;
        action performArchitectAcceptance;

        first validateHandoff then prepareWork;
        first prepareWork then implementWork;
        first implementWork then runIndependentQa;
        first runIndependentQa then runWorkflowAudit;
        first runWorkflowAudit then assembleEvidence;
        first assembleEvidence then performArchitectAcceptance;
    }

    action def SpecialistLifecycle {
        out item candidate : SpecialistCandidate;
        action assessGap;
        action acquireSources;
        action freezeCorpus;
        action stageCandidate;
        action qualifyCandidate;
        action approveRegistryAtBoundary;

        first assessGap then acquireSources;
        first acquireSources then freezeCorpus;
        first freezeCorpus then stageCandidate;
        first stageCandidate then qualifyCandidate;
        first qualifyCandidate then approveRegistryAtBoundary;
    }

    part def EngineeringSystem {
        part architect : Architect;
        part auditor : WorkflowAuditor;
        part preparation : PreparationGroup;
        part implementation : ImplementationGroup;
        part qaQc : ProjectSmeGroup;
        part specialistFactory : SpecialistFactory;
        part monitor : RepoEventMonitor;
        part evidenceStore : EvidenceStore;
        exhibit state lifecycle : ProjectLifecycle;
        perform action delivery : PhaseDelivery;
        perform action specialistDevelopment : SpecialistLifecycle;
    }

    part engineeringSystem : EngineeringSystem;

    requirement <'EC-01'> BaselineTrace {
        subject systemUnderTest : EngineeringSystem;
        doc /* Every accepted requirement shall map to an approved work item, verification case and immutable evidence. */
    }
    requirement <'EC-02'> HandoffLifecycle {
        subject systemUnderTest : EngineeringSystem;
        doc /* Starts shall be acknowledged once. Acceptance shall precede a successor start.
                Only a valid project complete handoff shall end monitoring after acknowledgment. */
    }
    requirement <'EC-03'> IndependentReview {
        subject systemUnderTest : EngineeringSystem;
        doc /* QA/QC and workflow audit shall submit separate evidence before Architect acceptance. */
    }
    requirement <'EC-04'> ArchitectQualification {
        subject systemUnderTest : EngineeringSystem;
        doc /* Architect and roster promotion shall pass blind capability, workflow and resource gates. */
    }
    requirement <'EC-05'> SpecialistProvenance {
        subject systemUnderTest : EngineeringSystem;
        doc /* Training evidence shall identify eligible data, compatible artifacts, verifier and held-out results. */
    }
    requirement <'EC-06'> SpecialistPromotion {
        subject systemUnderTest : EngineeringSystem;
        doc /* Specialist changes shall be staged, independently verified and rolled back by registry version if needed. */
    }
    requirement <'EC-07'> IncrementCloseout {
        subject systemUnderTest : EngineeringSystem;
        doc /* The pilot shall demonstrate two gated increments, rework, recovery and accepted closeout. */
    }

    verification def <'VC-01'> CheckTrace {
        subject actualSystem : EngineeringSystem;
        objective { verify BaselineTrace; }
    }
    verification def <'VC-02'> CheckEvents {
        subject actualSystem : EngineeringSystem;
        objective { verify HandoffLifecycle; }
    }
    verification def <'VC-03'> CheckSeparation {
        subject actualSystem : EngineeringSystem;
        objective { verify IndependentReview; }
    }
    verification def <'VC-04'> CheckBlindBenchmarks {
        subject actualSystem : EngineeringSystem;
        objective { verify ArchitectQualification; }
    }
    verification def <'VC-05'> CheckCorpusAndAdapterLineage {
        subject actualSystem : EngineeringSystem;
        objective { verify SpecialistProvenance; }
    }
    verification def <'VC-06'> CheckPromotionAndRollback {
        subject actualSystem : EngineeringSystem;
        objective { verify SpecialistPromotion; }
    }
    verification def <'VC-07'> CheckPilotClosure {
        subject actualSystem : EngineeringSystem;
        objective { verify IncrementCloseout; }
    }
}
