// Drop-in Unreal Engine 5 C++ ActorComponent contract for npc-sidecar (Apache-2.0).
// Auto-launches sidecar-daemon, sends 5 Hz proximity + player speech, and dispatches
// 3-channel outputs (visemes, emotion blendshapes, Behavior Tree action triggers).

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "NpcSidecarComponent.generated.h"

DECLARE_DYNAMIC_MULTICAST_DELEGATE_ThreeParams(
    FOnNpcTurnReceived,
    const FString&, SpeechText,
    const FString&, EmotionTag,
    const FString&, ActionName
);

UCLASS(ClassGroup=(AI), meta=(BlueprintSpawnableComponent))
class NPCSIDECAR_API UNpcSidecarComponent : public UActorComponent
{
    GENERATED_BODY()

public:
    UNpcSidecarComponent();

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="NPC Sidecar")
    FString NpcId = TEXT("torin_blacksmith");

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="NPC Sidecar")
    FString DaemonHost = TEXT("127.0.0.1");

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="NPC Sidecar")
    int32 DaemonPort = 7777;

    UPROPERTY(BlueprintAssignable, Category="NPC Sidecar")
    FOnNpcTurnReceived OnNpcTurnReceived;

    UFUNCTION(BlueprintCallable, Category="NPC Sidecar")
    void SendProximity(float DistanceMeters);

    UFUNCTION(BlueprintCallable, Category="NPC Sidecar")
    void SetStoryFlag(const FString& FlagId, bool bValue);

    UFUNCTION(BlueprintCallable, Category="NPC Sidecar")
    void SendPlayerTurn(const FString& PlayerUtterance, const FString& ZoneName);
};
